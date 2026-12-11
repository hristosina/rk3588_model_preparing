"""Export official DETR checkpoints and compile static ONNX graphs for RK3588."""

import argparse
from collections.abc import Mapping
from functools import partial
from importlib.metadata import version
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RTDETR_CONFIGS = {
    "rtdetr_r18": ("rtdetr_pytorch", "rtdetr/rtdetr_r18vd_6x_coco.yml"),
    "rtdetrv2_s": ("rtdetrv2_pytorch", "rtdetrv2/rtdetrv2_r18vd_120e_coco.yml"),
}
OPSET = 17


def export_attention(forward, *args, **kwargs):
    # В PyTorch 2.0 явная ветка attention экспортируется без оператора SDPA.
    kwargs["need_weights"] = True
    return forward(*args, **kwargs)


def box_sampling_locations(sampling_offsets, query, reference_points, heads, levels, points):
    """Keep bounding-box sampling arithmetic in 4-D for Toolkit2 2.5.0."""
    batch, queries = query.shape[:2]
    reference = reference_points.reshape(batch, queries, 1, 4)
    offsets = sampling_offsets(query).reshape(batch, queries, heads * levels * points, 2)
    locations = reference[..., :2] + (offsets / points) * reference[..., 2:] * 0.5
    return locations.reshape(batch, queries, heads, levels, points, 2)


def export_deformable_attention(module, query, reference_points, value, value_spatial_shapes, value_mask=None):
    batch, queries = query.shape[:2]
    heads, levels, points = module.num_heads, module.num_levels, module.num_points
    value = module.value_proj(value)
    if value_mask is not None:
        value = value * value_mask.unsqueeze(-1).to(value.dtype)
    value = value.reshape(batch, -1, heads, module.head_dim)

    # The R18 decoder supplies one [cx, cy, w, h] reference per query.
    # Folding heads, levels and points avoids the broken 6-D broadcast Mul.
    locations = box_sampling_locations(module.sampling_offsets, query, reference_points, heads, levels, points)

    weights = module.attention_weights(query).reshape(batch, queries, heads, levels * points)
    weights = weights.softmax(dim=-1).reshape(batch, queries, heads, levels, points)
    return module.output_proj(module.ms_deformable_attn_core(
        value, value_spatial_shapes, locations, weights,
    ))


def export_rf_deformable_attention(
    module, query, reference_points, input_flatten, input_spatial_shapes,
    input_level_start_index, input_padding_mask=None,
):
    from rfdetr.models.ops.functions import ms_deform_attn_core_pytorch

    if not module._export:
        # Roboflow first checks the model in regular evaluation mode.
        return type(module).forward(
            module, query, reference_points, input_flatten, input_spatial_shapes,
            input_level_start_index, input_padding_mask,
        )

    batch, queries = query.shape[:2]
    length = input_flatten.shape[1]
    heads, levels, points = module.n_heads, module.n_levels, module.n_points
    value = module.value_proj(input_flatten)
    if input_padding_mask is not None:
        value = value.masked_fill(input_padding_mask[..., None], 0)
    value = value.transpose(1, 2).reshape(batch, heads, module.d_model // heads, length)

    locations = box_sampling_locations(module.sampling_offsets, query, reference_points, heads, levels, points)
    weights = module.attention_weights(query).reshape(batch, queries, heads, levels * points).softmax(dim=-1)
    return module.output_proj(ms_deform_attn_core_pytorch(value, input_spatial_shapes, locations, weights))


def export_rtdetr(model_name, weights, config, output):
    import torch

    source_dir, default_config = RTDETR_CONFIGS[model_name]
    repo = ROOT / "rtdetr_upstream" / source_dir
    if not (repo / "src" / "core").is_dir():
        raise FileNotFoundError(f"Нет исходного кода {repo}. Запустите setup_detr.sh {model_name}")
    sys.path.insert(0, str(repo))
    from src.core import YAMLConfig

    cfg = YAMLConfig(str(config or repo / "configs" / default_config))
    # Полный checkpoint уже содержит backbone; загрузка ImageNet-весов не нужна.
    backbone = cfg.yaml_cfg.get("PResNet", {})
    if backbone.get("depth") != 18:
        raise ValueError("Для этой модели нужен YAML с PResNet глубины 18")
    backbone["pretrained"] = False
    if model_name == "rtdetr_r18":
        encoder_size = cfg.yaml_cfg["HybridEncoder"].get("eval_spatial_size")
        decoder_size = cfg.yaml_cfg["RTDETRTransformer"].get("eval_spatial_size")
        size = encoder_size or decoder_size or [640, 640]
        if any(value is not None and value != size for value in (encoder_size, decoder_size)):
            raise ValueError("Размеры eval_spatial_size энкодера и декодера должны совпадать")
    else:
        size = cfg.yaml_cfg.get("eval_spatial_size") or [640, 640]
    if len(size) != 2 or any(not isinstance(value, int) or value <= 0 or value % 32 for value in size):
        raise ValueError("Размер eval_spatial_size должен содержать H и W, кратные 32")

    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    state = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
    detector = cfg.model
    detector.load_state_dict(state, strict=True)

    class RawDetections(torch.nn.Module):
        def __init__(self, detector):
            super().__init__()
            self.detector = detector

        def forward(self, images):
            predictions = self.detector(images)
            return predictions["pred_boxes"], predictions["pred_logits"]

    if model_name == "rtdetr_r18":
        from src.zoo.rtdetr.rtdetr_decoder import MSDeformableAttention

        for module in detector.modules():
            if isinstance(module, torch.nn.MultiheadAttention):
                module.forward = partial(export_attention, module.forward)
            elif isinstance(module, MSDeformableAttention):
                module.forward = partial(export_deformable_attention, module)
    else:
        torch.backends.mha.set_fastpath_enabled(False)
    torch.onnx.export(
        RawDetections(detector.deploy()).eval(),
        torch.zeros(1, 3, *size, dtype=torch.float32),
        str(output),
        input_names=["images"],
        output_names=["pred_boxes", "pred_logits"],
        opset_version=OPSET,
    )


def export_rfdetr(weights, output):
    import torch
    from rfdetr import RFDETRNano
    from rfdetr.models.ops.modules import MSDeformAttn

    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    state = checkpoint["model"]
    metadata = checkpoint.get("args")
    if not isinstance(metadata, Mapping):
        metadata = vars(metadata) if hasattr(metadata, "__dict__") else {}
    geometry = {
        key: metadata[key]
        for key in ("resolution", "positional_encoding_size")
        if metadata.get(key) is not None
    }
    # Как в загрузчике Roboflow, ширина головы включает дополнительный класс.
    model = RFDETRNano(
        pretrain_weights=None,
        device="cpu",
        num_classes=state["class_embed.bias"].shape[0] - 1,
        **geometry,
    )
    detector = model.model.model
    detector.load_state_dict(state, strict=True)
    detector.eval()
    for module in detector.modules():
        if isinstance(module, MSDeformAttn):
            module.forward = partial(export_rf_deformable_attention, module)
    torch.backends.mha.set_fastpath_enabled(False)
    model.export(
        output_dir=str(output.parent), batch_size=1, opset_version=OPSET,
        simplify=False, verbose=False,
    )
    (output.parent / "inference_model.onnx").replace(output)


def check_onnx(path):
    import onnx

    onnx.checker.check_model(str(path))
    model = onnx.load(str(path), load_external_data=False)
    inputs = model.graph.input
    if len(inputs) != 1:
        raise ValueError("В ONNX ожидается один вход изображения")
    tensor = inputs[0].type.tensor_type
    shape = [dim.dim_value for dim in tensor.shape.dim]
    if tensor.elem_type != onnx.TensorProto.FLOAT or len(shape) != 4 or shape[:2] != [1, 3] or min(shape) <= 0:
        raise ValueError("В ONNX ожидается статический вход float32 [1, 3, H, W]")
    if any(node.op_type == "GridSample" for node in model.graph.node):
        raise ValueError("ONNX содержит GridSample. Повторите экспорт из checkpoint этим скриптом")
    print(f"ONNX validation: OK ({inputs[0].name} {shape})", flush=True)


def convert_rknn(model_name, onnx_path, output, log):
    installed = version("rknn-toolkit2")
    if installed != "2.5.0":
        raise RuntimeError(f"Требуется RKNN-Toolkit2 2.5.0, установлен {installed}")

    from rknn.api import RKNN

    config = {"target_platform": "rk3588", "float_dtype": "float16"}
    if model_name == "rfdetr_nano":
        # Toolkit2 2.5.0 fails on these fusions in the RF-DETR decoder and backbone.
        config["disable_rules"] = [
            "fuse_matmul_softmax_matmul_to_sdpa",
            "fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa",
        ]
    rknn = RKNN(verbose=True, verbose_file=str(log))
    try:
        for step, options in (
            (rknn.config, config),
            (rknn.load_onnx, {"model": str(onnx_path)}),
            (rknn.build, {"do_quantization": False}),
            (rknn.export_rknn, {"export_path": str(output)}),
        ):
            status = step(**options)
            if status != 0:
                raise RuntimeError(f"RKNN {step.__name__}: код ошибки {status}")
    finally:
        rknn.release()

    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"RKNN не создан: {output}")


def main(model_name, argv):
    parser = argparse.ArgumentParser(
        prog=f"{model_name}/pt_to_rknn.sh",
        description="Экспорт доверенного checkpoint в статический ONNX и RKNN для RK3588.",
    )
    parser.add_argument("source", type=Path, help="checkpoint .pth/.pt или ONNX с --from-onnx")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--onnx-only", action="store_true", help="выполнить только экспорт в ONNX")
    modes.add_argument("--from-onnx", action="store_true", help="преобразовать существующий ONNX в RKNN")
    if model_name in RTDETR_CONFIGS:
        parser.add_argument("--config", type=Path, help="YAML обучения с исходной структурой __include__")
    args = parser.parse_args(argv)
    config = getattr(args, "config", None)

    suffixes = (".onnx",) if args.from_onnx else (".pth", ".pt")
    source = args.source.resolve()
    if source.suffix not in suffixes or not source.is_file() or source.stat().st_size == 0:
        parser.error(f"Требуется существующий непустой файл {' или '.join(suffixes)}: {source}")
    if config is not None:
        config = config.resolve()
        if args.from_onnx or not config.is_file() or config.suffix not in (".yml", ".yaml"):
            parser.error("--config требует существующий YAML и используется при экспорте из checkpoint")

    model_dir = ROOT / model_name
    suffix = "_no_gridsample_masked" if model_name == "rtdetrv2_s" else "_no_gridsample"
    name = source.stem if args.from_onnx else f"{source.stem}{suffix}"
    with TemporaryDirectory(prefix=".export.", dir=model_dir) as work_dir:
        work = Path(work_dir)
        onnx_path = source if args.from_onnx else work / f"{name}.onnx"
        if not args.from_onnx:
            print(f"==> Экспорт {model_name}: {source.name} -> ONNX", flush=True)
            from bilinear_sampling import grid_sample

            sampler = partial(grid_sample, pad_features=model_name != "rtdetrv2_s")
            with patch("torch.nn.functional.grid_sample", sampler):
                if model_name in RTDETR_CONFIGS:
                    export_rtdetr(model_name, source, config, onnx_path)
                else:
                    export_rfdetr(source, onnx_path)
        check_onnx(onnx_path)
        if not args.onnx_only:
            print("==> ONNX -> RKNN (rk3588, без INT8)", flush=True)
            rknn_path = work / f"{name}.rknn"
            convert_rknn(model_name, onnx_path, rknn_path, model_dir / f"{name}.build.log")

        if not args.from_onnx:
            print(f"Готово: {onnx_path.replace(model_dir / onnx_path.name)}")
        if not args.onnx_only:
            print(f"Готово: {rknn_path.replace(model_dir / rknn_path.name)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
