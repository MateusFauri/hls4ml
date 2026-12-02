"""Brevitas -> QONNX -> hls4ml. Usado por 1_train_t1_brevitas (exportação) e 2_synth_t1 (síntese).

O hls4ml não lê camadas Brevitas direto pelo frontend PyTorch; o caminho suportado é exportar
para QONNX (nós Quant), limpar o grafo com o pacote qonnx, passar para channels-last e converter
com hls4ml.converters.convert_from_onnx_model (ver docs/frontend/qonnx.rst).

Nomes das camadas no grafo QONNX limpo (são as chaves de hls_config["LayerName"]):
    Quant_3            entrada (uint8)          -> vira Quant_3_act (ap_ufixed<8,0>)
    Conv_0 / Relu_0    conv1 + relu1            -> Conv2D_Conv_0
    Conv_1 / Relu_1    conv2 + relu2            -> Conv2D_Conv_1 (PointwiseConv2D)
    MatMul_0           fc1                      -> Dense_MatMul_0
O hls4ml renomeia Conv/MatMul (prefixo Conv2D_/Dense_) mas copia a configuração da chave
original, então RF e Strategy são definidos em "Conv_0", "Conv_1" e "MatMul_0".
"""

import os

import numpy as np
import torch

from cnn_base import INPUT_SHAPE

PROJECTS_DIR = "t1_projects"
INPUT_LAYER = "global_in"
DENSE_LAYERS = ("MatMul_0",)


# ---------------------------------------------------------------- QONNX

def export_qonnx(model, output_dir, name="model"):
    """Exporta o modelo Brevitas para QONNX e gera a versão limpa/channels-last que o hls4ml lê.

    Arquivos:
        <name>_qonnx.onnx  exportação crua do Brevitas (NCHW)
        <name>_clean.onnx  após cleanup + channels-last (NHWC) + GemmToMatMul + cleanup
    """
    from brevitas.export import export_qonnx as brevitas_export_qonnx
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.transformation.channels_last import ConvertToChannelsLastAndClean
    from qonnx.transformation.gemm_to_matmul import GemmToMatMul
    from qonnx.util.cleanup import cleanup_model

    os.makedirs(output_dir, exist_ok=True)
    raw_path = os.path.join(output_dir, f"{name}_qonnx.onnx")
    clean_path = os.path.join(output_dir, f"{name}_clean.onnx")

    model = model.cpu().eval()
    brevitas_export_qonnx(model, torch.zeros(INPUT_SHAPE), raw_path)

    qonnx_model = ModelWrapper(raw_path)
    qonnx_model = cleanup_model(qonnx_model)
    qonnx_model = qonnx_model.transform(ConvertToChannelsLastAndClean(make_input_channels_last=True))
    qonnx_model = qonnx_model.transform(GemmToMatMul())
    qonnx_model = cleanup_model(qonnx_model)
    qonnx_model.save(clean_path)

    print(f"QONNX salvo em:\n  {raw_path}\n  {clean_path}")
    return clean_path


def load_qonnx(path):
    from qonnx.core.modelwrapper import ModelWrapper

    return ModelWrapper(path)


def print_qonnx_graph(qonnx_model):
    print("Entrada:", [d.dim_value for d in qonnx_model.graph.input[0].type.tensor_type.shape.dim])
    for node in qonnx_model.graph.node:
        print(f"  {node.name:12s} {node.op_type}")


def to_nhwc(X):
    """(N, C, H, W) -> (N, H, W, C) contíguo, layout de entrada do modelo hls4ml."""
    return np.ascontiguousarray(np.asarray(X).transpose(0, 2, 3, 1))


def run_qonnx(qonnx_model, X_nhwc):
    """Executa o grafo QONNX (qonnx.core.onnx_exec), uma imagem por vez. Serve para conferir
    a exportação; é lento, use poucas imagens."""
    import onnxruntime
    from qonnx.core.onnx_exec import execute_onnx

    onnxruntime.set_default_logger_severity(3)  # o grafo QONNX é opset 1; esconde os avisos
    in_name, out_name = qonnx_model.graph.input[0].name, qonnx_model.graph.output[0].name
    return np.concatenate([execute_onnx(qonnx_model, {in_name: X_nhwc[i:i + 1]})[out_name]
                           for i in range(len(X_nhwc))])


# ---------------------------------------------------------------- configuração hls4ml

def make_hls_config(qonnx_model, backend, reuse_factor=1, strategy="Resource"):
    import hls4ml

    config = hls4ml.utils.config.config_from_onnx_model(
        qonnx_model, granularity="name", backend=backend,
        default_precision="fixed<16,6>", default_reuse_factor=reuse_factor,
    )
    # porta de entrada com 8 bits (uint8 * 2^-8) em vez do padrão fixed<16,6>
    config["LayerName"][INPUT_LAYER]["Precision"]["result"] = "ufixed<8,0>"
    config["Model"]["Strategy"] = strategy
    return config


def apply_layer_rf_profile(hls_config, layer_rf_profile):
    """Aplica RF individual por camada (chaves = nomes do grafo QONNX, ex. Conv_0)."""
    for layer_name, rf in layer_rf_profile.items():
        if layer_name not in hls_config.get("LayerName", {}):
            print(f"[AVISO] Camada {layer_name!r} não está em hls_config['LayerName']; RF não aplicado.")
            continue
        hls_config["LayerName"][layer_name]["ReuseFactor"] = int(rf)


def apply_dense_strategy(hls_config, dense_strategy, reuse_factor=None):
    """Sobrescreve a Strategy (e opcionalmente o RF) só da Dense (MatMul_0).

    Em Latency o hls4ml desenrola a Dense inteira (2048 * 6 multiplicações) independentemente
    do RF; com Flatten grande isso derruba o Vitis HLS.
    """
    for name in DENSE_LAYERS:
        if name not in hls_config["LayerName"]:
            print(f"[AVISO] Camada {name!r} não está em hls_config['LayerName'].")
            continue
        hls_config["LayerName"][name]["Strategy"] = dense_strategy
        if reuse_factor is not None:
            hls_config["LayerName"][name]["ReuseFactor"] = int(reuse_factor)
        print(f"Strategy de {name} = {dense_strategy}"
              + (f" (RF={reuse_factor})" if reuse_factor is not None else ""))


def trace_layers(config):
    config["Model"]["TraceOutput"] = True
    for layer in config["LayerName"]:
        config["LayerName"][layer]["Trace"] = True


def config_key(layer_name, config_keys):
    """Nome do ModelGraph (ex. Conv2D_Conv_0) -> chave do grafo QONNX (ex. Conv_0)."""
    if layer_name in config_keys:
        return layer_name
    for key in config_keys:
        if layer_name.endswith("_" + key):
            return key
    return layer_name


def print_precisions(hls_model):
    """Precisão de saída, pesos e acumulador de cada camada do ModelGraph."""
    for layer in hls_model.get_layers():
        out = layer.get_output_variable().type.precision
        pesos = {k: str(w.type.precision) for k, w in layer.weights.items() if k == "weight"}
        accum = layer.get_attr("accum_t")
        extra = f"  pesos={pesos['weight']}" if pesos else ""
        extra += f"  accum={accum.precision}" if accum is not None else ""
        rf = layer.get_attr("reuse_factor")
        extra += f"  RF={rf}" if pesos and rf is not None else ""
        print(f"  {layer.name:22s} {layer.class_name:16s} saída={out}{extra}")


def make_output_dir(base_dir, io_type, reuse_factor, strategy, clock_period_ns, rf_profile=None,
                    dense_strategy=None, suffix="", projects_dir=PROJECTS_DIR):
    """Mesmo padrão de nome da versão QKeras: prj_<modelo>_<io>_<rf>_<strategy>[...]."""
    profile_labels = {"min": "rfmin", "mid": "rfmed", "max": "rfmax"}
    rf_label = f"rf{reuse_factor}" if rf_profile is None else profile_labels.get(rf_profile, rf_profile)

    name = f"prj_{base_dir}_{io_type}_{rf_label}_{strategy}"
    if dense_strategy is not None and dense_strategy != strategy:
        name += f"_dense{dense_strategy}"
    if clock_period_ns != 10:
        name += "_cp" + str(clock_period_ns).replace(".", "p")
    name += suffix

    output_dir = os.path.join(".", projects_dir, name)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def save_accuracy(y_torch, y_hls, y_true, output_dir):
    """Acurácia do PyTorch e do hls4ml (csim) + concordância entre as duas saídas."""
    acc_torch = float(np.mean(np.argmax(y_torch, 1) == y_true))
    acc_hls = float(np.mean(np.argmax(y_hls, 1) == y_true))
    concord = float(np.mean(np.argmax(y_torch, 1) == np.argmax(y_hls, 1)))
    max_diff = float(np.max(np.abs(y_torch - y_hls)))

    print(f"Accuracy base (PyTorch/Brevitas): {acc_torch:.6f}")
    print(f"Accuracy after hls4ml:           {acc_hls:.6f}")
    print(f"Mesma classe nas duas:           {concord:.6f}")
    print(f"Maior diferença nos logits:      {max_diff:.3g}")

    with open(os.path.join(output_dir, "accuracy.txt"), "w") as f:
        f.write(f"Accuracy base: {acc_torch:.6f}\n")
        f.write(f"Accuracy after hls4ml: {acc_hls:.6f}\n")
        f.write(f"Argmax agreement: {concord:.6f}\n")
        f.write(f"Max abs logit diff: {max_diff:.6g}\n")
    return acc_torch, acc_hls


# ---------------------------------------------------------------- reuse factor por camada

def estimate_layer_cycles(info, rf, strategy="Resource"):
    """Ciclos por imagem de uma camada io_stream com ReuseFactor `rf` (Vitis, nnet_*_stream.h).

    Mesmo modelo de custo da versão QKeras (tensorflow/sat_6/t1/utils.py):
    - Conv2D em Latency (line buffer): II=RF por pixel de entrada (já com padding).
    - Conv2D em Resource: ~4 ciclos por pixel sem saída e ~RF+9 por pixel de saída
      (com RF=1 o HLS faz pipeline com II 8 em todos os pixels).
    - PointwiseConv2D (1x1): II=RF por pixel de saída (+4 de controle quando RF > 1).
    - Dense: lê a entrada (um pixel por ciclo) e depois roda com II=RF.
    """
    if "Pointwise" in info["type"]:
        return info["out_pixels"] * (rf + 4 if rf > 1 else 1)
    if "Conv" in info["type"]:
        if strategy != "Resource":
            return info["in_pixels"] * rf
        if rf == 1:
            return info["in_pixels"] * 8
        return (info["in_pixels"] - info["out_pixels"]) * 4 + info["out_pixels"] * (rf + 9)
    return info["in_pixels"] + rf


def rf_profile_for_fps(layers, target_fps, clock_period_ns, strategy="Resource"):
    """Como o SetFolding do FINN: para cada camada, o maior RF válido cujo custo estimado cabe em
    f_clk / target_fps ciclos. Se nenhum RF atinge o alvo, usa o de menor custo estimado."""
    alvo = 1e9 / (target_fps * clock_period_ns)
    profile, pior = {}, 0
    print(f"\nPerfil para {target_fps:g} FPS (alvo: {alvo:,.0f} ciclos/imagem @ {clock_period_ns} ns):")
    for info in layers:
        custo = lambda r: estimate_layer_cycles(info, r, strategy)  # noqa: E731
        ok = [r for r in info["valid_rf"] if custo(r) <= alvo]
        rf = max(ok) if ok else min(info["valid_rf"], key=lambda r: (custo(r), -r))
        pior = max(pior, custo(rf))
        profile[info["key"]] = rf
        aviso = "" if ok else "  <- não atinge o alvo nem com o menor RF"
        print(f"  {info['key']} ({info['type']}): RF={rf}, ~{custo(rf):,.0f} ciclos{aviso}")
    print(f"  FPS estimado: {1e9 / (pior * clock_period_ns):,.0f}")
    return profile


def fps_profile_name(fps):
    return f"fps{fps:g}"


def get_layer_rf_profiles(qonnx_model, backend_name, fpga_part, io_type, clock_period_ns, strategy,
                          base_dir, target_fps=None, projects_dir=PROJECTS_DIR):
    """Perfis de RF por camada ("min"/"mid"/"max" e "fps<N>") a partir das dimensões internas do
    hls4ml: converte uma vez com RF=1 e usa backend.get_layer_mult_size / get_valid_reuse_factors."""
    import hls4ml

    backend_obj = hls4ml.backends.get_backend(backend_name)
    probe_config = make_hls_config(qonnx_model, backend_name, reuse_factor=1, strategy=strategy)
    # a conversão acrescenta as chaves renomeadas (Conv2D_Conv_0...) no próprio dict
    config_keys = list(probe_config["LayerName"])
    probe_dir = os.path.join(".", projects_dir, "_rf_profile_probe",
                             f"{base_dir}_{io_type}_{strategy}_cp{str(clock_period_ns).replace('.', 'p')}")
    probe_model = hls4ml.converters.convert_from_onnx_model(
        qonnx_model, hls_config=probe_config, output_dir=probe_dir, part=fpga_part,
        clock_period=clock_period_ns, io_type=io_type, backend=backend_name,
    )

    profiles = {"min": {}, "mid": {}, "max": {}}
    report = []
    canais = 1  # largura do stream que chega em cada camada (para estimar a leitura da Dense)
    for layer in probe_model.get_layers():
        try:
            n_in, n_out = backend_obj.get_layer_mult_size(layer)
        except Exception:
            n_in = None

        if n_in is not None:
            valid_rf = backend_obj.get_valid_reuse_factors(n_in=int(n_in), n_out=int(n_out))
            if valid_rf:
                key = config_key(layer.name, config_keys)
                mid_target = (valid_rf[0] + valid_rf[-1]) / 2
                profiles["min"][key] = valid_rf[0]
                profiles["mid"][key] = min(valid_rf, key=lambda r: (abs(r - mid_target), r))
                profiles["max"][key] = valid_rf[-1]
                h_in, w_in = layer.get_attr("in_height") or 1, layer.get_attr("in_width") or 1
                report.append({
                    "key": key, "type": layer.class_name, "n_in": int(n_in), "n_out": int(n_out),
                    "valid_rf": valid_rf,
                    "in_pixels": h_in * w_in if "Conv" in layer.class_name else max(1, int(n_in) // canais),
                    "out_pixels": (layer.get_attr("out_height") or 1) * (layer.get_attr("out_width") or 1),
                })

        for attr in ("n_filt", "n_chan"):
            if layer.get_attr(attr):
                canais = int(layer.get_attr(attr))
                break

    if not report:
        raise RuntimeError("Nenhuma camada Dense/Conv encontrada no ModelGraph temporário.")

    print("\nRFs válidos por camada (dimensões internas do hls4ml):")
    for row in report:
        print(f"  {row['key']} ({row['type']}): n_in={row['n_in']}, n_out={row['n_out']}, "
              f"min={profiles['min'][row['key']]}, mid={profiles['mid'][row['key']]}, "
              f"max={profiles['max'][row['key']]} ({len(row['valid_rf'])} RFs: {row['valid_rf']})")

    for fps in target_fps or []:
        profiles[fps_profile_name(fps)] = rf_profile_for_fps(report, fps, clock_period_ns, strategy)
    return profiles


# ---------------------------------------------------------------- scripts Tcl do projeto

def apply_max_threads(output_dir, max_threads):
    """Insere `set_param general.maxThreads N` nos scripts Tcl (reduz memória do Vitis/Vivado)."""
    line = f"catch {{set_param general.maxThreads {int(max_threads)}}}\n"
    for script in ("build_prj.tcl", "vivado_synth.tcl"):
        path = os.path.join(output_dir, script)
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            lines = [l for l in f.readlines() if "general.maxThreads" not in l]
        idx = next((i + 1 for i, l in enumerate(lines)
                    if "project.tcl" in l and l.lstrip().startswith("source")), 0)
        lines.insert(idx, line)
        with open(path, "w") as f:
            f.writelines(lines)
        print(f"maxThreads={max_threads} aplicado em {path}")


_MARCA = "# hls4ml-timing"
_ANTES_SYNTH = f"""{_MARCA}
set xdc [file join $tcldir vivado_clock.xdc]
set f [open $xdc w]
puts $f "create_clock -period $clock_period -name ap_clk \\[get_ports ap_clk\\]"
close $f
read_xdc $xdc
"""
_DEPOIS_UTIL = f"""{_MARCA}
report_timing_summary -max_paths 10 -file vivado_timing.rpt
"""


def add_vivado_timing(output_dir):
    """Restrição de clock antes do synth_design e report_timing_summary depois do
    report_utilization no vivado_synth.tcl (gera vivado_timing.rpt). Idempotente."""
    path = os.path.join(output_dir, "vivado_synth.tcl")
    if not os.path.isfile(path):
        print(f"[AVISO] {path} não encontrado; timing do Vivado não configurado.")
        return False
    with open(path) as f:
        linhas = f.readlines()
    if any(_MARCA in l for l in linhas):
        return True
    saida = []
    for linha in linhas:
        if linha.lstrip().startswith("synth_design"):
            saida.append(_ANTES_SYNTH)
        saida.append(linha)
        if linha.lstrip().startswith("report_utilization"):
            saida.append(_DEPOIS_UTIL)
    with open(path, "w") as f:
        f.writelines(saida)
    print(f"Timing do Vivado configurado em {path}")
    return True
