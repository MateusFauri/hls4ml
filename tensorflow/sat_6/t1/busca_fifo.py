"""Profundidade mínima das FIFOs que não piora o FPS nem muda a saída, nas redes comparadas com o FINN.

Passo a passo (para cada rede, partindo do projeto com a FifoDepthOptimization do hls4ml, modo "opt"):
1. a otimização do hls4ml já mediu a ocupação máxima de cada FIFO (ponto de partida seguro);
2. só as FIFOs em memória (módulo `myproject_fifo_w*_d*_A` no RTL) são candidatas: as de registrador
   de deslocamento (`_S`, 1 ou 2 posições) já são mínimas;
3. busca binária, FIFO por FIFO, da entrada para a saída, na simulação RTL (sem refazer a síntese: a
   profundidade entra por `defparam` em sim/verilog/fifo_para.vh). Uma profundidade é aceita se a simulação
   termina, o intervalo entre imagens não aumenta e a saída é igual bit a bit à da referência;
4. testbench com N_IMG imagens seguidas (o erro com FIFO rasa só aparece da 2ª imagem em diante);
5. folga: se a profundidade logo abaixo do mínimo dá saída errada (e não só mais lenta), a FIFO fica com a
   profundidade da otimização do hls4ml. A profundidade 1 não é testada (FIFO em memória com 1 posição dá saída
   errada sempre); cada FIFO testa 2 primeiro e só faz a busca binária se 2 não servir. A configuração final é
   simulada de novo, com todas juntas.

O experimentos.py chama buscar() automaticamente entre o passo 1 (projetos_opt/<rede>_fifoopt) e a síntese final
(projetos/<rede>_fifobusca). Redes: as da matriz final do experimentos.py com fifo "busca". As cópias de trabalho
(busca_fifo_trabalho/) são apagadas ao fim de cada rede.

python busca_fifo.py [--redes prj_4b_finn5000b_Resource_fifoopt ...] [--jobs 4]
python busca_fifo.py --relatorio     # relatorios/busca_fifo.md
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

AQUI = Path(__file__).resolve().parent
T1 = AQUI  # módulos auxiliares (cnn_base, utils, ...), dataset/ e dados_paper/ ficam nesta pasta
TRAB = AQUI / "busca_fifo_trabalho"
REL = AQUI / "relatorios"
SAIDA = REL / "busca_fifo.json"
N_IMG = 6
SETTINGS = "/opt/xilinx/Vitis_HLS/2024.2/settings64.sh"
TRAVA = threading.Lock()


def redes():
    """Projetos de partida (FIFO otimizada pelo hls4ml, projetos_opt/) da matriz final do experimentos.py."""
    import experimentos

    return [experimentos.opt_de(e)["nome"] for e in experimentos.matriz() if e["fifo"] == "busca"]


def pasta_opt(nome):
    return AQUI / "projetos_opt" / nome


def sh(cmd, cwd, log=None, timeout=3 * 3600):
    """Roda um comando bash com o ambiente do Vitis; devolve (código, saída)."""
    p = subprocess.run(["bash", "-c", f"source {SETTINGS} >/dev/null 2>&1; {cmd}"], cwd=cwd,
                       capture_output=True, text=True, timeout=timeout)
    if log:
        Path(log).write_text(p.stdout + p.stderr)
    return p.returncode, p.stdout + p.stderr


def fifos_rtl(p):
    """FIFOs do RTL na ordem do top: nome do stream -> (largura, profundidade, 'A' memória | 'S' shift reg)."""
    v = (p / "myproject_prj" / "solution1" / "syn" / "verilog" / "myproject.v").read_text()
    return {m.group(4): (int(m.group(1)), int(m.group(2)), m.group(3))
            for m in re.finditer(r"myproject_fifo_w(\d+)_d(\d+)_([AS]) (\w+)_U\s*\(", v)}


def camadas(p):
    """Nome do stream (layerN_out) -> camada que escreve nele (como no tcc_status.json)."""
    cpp = (p / "firmware" / "myproject.cpp").read_text()
    return {m.group(1): m.group(2) for m in re.finditer(r"nnet::\w+<.*?>\(\w+, (layer\d+_out)\b.*?// (\w+)", cpp)}


# ---------------------------------------------------------------- preparação
def sim_dir(p):
    return p / "myproject_prj" / "solution1" / "sim" / "verilog"


def preparar(nome):
    """Cópia do projeto (sem Vivado, implementação e simulação antigas), testbench com N_IMG imagens e uma
    cosim normal para gerar a simulação RTL."""
    orig = pasta_opt(nome)
    dst = TRAB / nome
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(orig, dst, ignore=shutil.ignore_patterns("vivado_extra", "impl", "sim", "*.jou", "*.backup.log"))
    bits = json.loads((orig / "tcc_status.json").read_text())["exp"]["bits"]
    code = f"""
import sys, numpy as np
sys.path.insert(0, {str(T1)!r})
from qkeras.utils import load_qmodel
from cnn_base import prepare_input
from utils import load_pickle_data
from cosim_projetos import escrever_tb
from pathlib import Path
q = load_qmodel({str(AQUI / 'models' / f't1_{bits}' / 'model.h5')!r})
X_raw, y = load_pickle_data({str(T1 / 'dataset' / 'sat6_test.pkl')!r})
X = np.ascontiguousarray(prepare_input(X_raw[:{N_IMG}], q))
escrever_tb(Path({str(dst)!r}), X, q.predict(X, verbose=0))
"""
    subprocess.run([sys.executable, "-c", code], cwd=T1, check=True, capture_output=True)
    cod, out = sh("vitis-run --tcl cosim_only.tcl --mode hls", dst, dst / "cosim_6img.log")
    if cod != 0 or not (sim_dir(dst) / "run_xsim.sh").is_file():
        raise RuntimeError(f"{nome}: cosim inicial falhou: {out[-1500:]}")
    return dst


def escrever_para(p, depths):
    linhas = []
    for nome, d in depths.items():
        bw = max(1, (d - 1).bit_length())
        linhas += [f"defparam AESL_inst_myproject.{nome}_U.DEPTH = {bw + 1}'d{d};",
                   f"defparam AESL_inst_myproject.{nome}_U.ADDR_WIDTH = 32'd{bw};"]
    (sim_dir(p) / "fifo_para.vh").write_text("\n" + "\n".join(linhas) + "\n")


# ---------------------------------------------------------------- uma simulação com profundidades dadas
def simular(p, depths):
    """xelab + xsim com as profundidades dadas (só as FIFOs em memória) e a checagem em C da saída."""
    sd = sim_dir(p)
    escrever_para(p, depths)
    for f in (".exit.err", ".aesl_error", "err.log"):
        (sd / f).unlink(missing_ok=True)
    t = time.time()
    cod, out = sh("sh ./run_xsim.sh", sd)
    tempos = [int(m.group(1)) for m in re.finditer(r"RTL Simulation : \d+ / \d+ \[[\d.]+%\] @ \"(\d+)\"", out)][1:]
    deadlock = "DEADLOCK" in out
    res = dict(depths=dict(depths), ok=(cod == 0 and len(tempos) == N_IMG and not deadlock), deadlock=deadlock,
               seg=round(time.time() - t, 1))
    if res["ok"]:
        ciclos = [x / 10_000 for x in tempos]  # ps -> ciclos de 10 ns
        res["latencia"] = round(ciclos[0])
        res["intervalo"] = round((ciclos[-1] - ciclos[0]) / (N_IMG - 1))
        log = p / "tb_data" / "rtl_cosim_results.log"
        log.unlink(missing_ok=True)
        sh("./cosim.pc.exe >/dev/null 2>&1 || true", sd.parent / "wrapc_pc")
        res["saida"] = log.read_text() if log.is_file() else None
    return res


def buscar(nome, log):
    try:
        return _buscar(nome, log)
    finally:
        shutil.rmtree(TRAB / nome, ignore_errors=True)  # libera o disco, também se der erro


def _buscar(nome, log):
    t0 = time.time()
    p = preparar(nome)
    rtl = fifos_rtl(p)
    cam = camadas(p)
    opt = {s: d for s, (_, d, impl) in rtl.items() if impl == "A"}  # candidatas: FIFOs em memória
    ref = simular(p, opt)
    if not ref["ok"] or ref["saida"] is None:
        raise RuntimeError(f"{nome}: referência falhou {ref}")
    sem_saida = lambda r: {k: v for k, v in r.items() if k != "saida"}
    out = dict(rede=nome, fifos_rtl={s: dict(largura=w, profundidade=d, memoria=i == "A", camada=cam.get(s))
                                     for s, (w, d, i) in rtl.items()},
               opt=opt, ref=sem_saida(ref), saida_ref=ref["saida"], passos=[])

    def bom(r):
        return r["ok"] and r["intervalo"] <= ref["intervalo"] and r["saida"] == ref["saida"]

    atual, minimo, limite = dict(opt), {}, {}

    def testar(s, d):
        r = simular(p, dict(atual, **{s: d}))
        ok = bom(r)
        motivo = "ok" if ok else ("trava" if not r["ok"] else "saida" if r["saida"] != ref["saida"] else "lenta")
        out["passos"].append(dict(fifo=s, depth=d, motivo=motivo, intervalo=r.get("intervalo"), seg=r["seg"]))
        with TRAVA:
            print(f"{nome} {s}={d}: {motivo} (intervalo {r.get('intervalo')}, ref {ref['intervalo']})", file=log, flush=True)
        return ok, motivo

    for s in opt:  # da entrada para a saída
        # 1 posição não é testada: FIFO em memória com profundidade 1 dá saída errada sempre (visto nos testes)
        lo, hi, ultimo_ruim = 2, atual[s], None  # hi é sempre bom
        if hi > 2:  # primeiro o menor possível; se não serve, busca binária em [3, opt]
            ok, motivo = testar(s, 2)
            if ok:
                hi = 2
            else:
                lo, ultimo_ruim = 3, (2, motivo)
        while lo < hi:
            mid = (lo + hi) // 2
            ok, motivo = testar(s, mid)
            if ok:
                hi = mid
            else:
                lo, ultimo_ruim = mid + 1, (mid, motivo)
        minimo[s] = hi
        # o que impede descer mais: o teste logo abaixo do mínimo (a busca binária sempre o faz)
        if hi <= 2:
            limite[s] = "1 posição"
        elif ultimo_ruim and ultimo_ruim[0] == hi - 1:
            limite[s] = ultimo_ruim[1]
        else:
            limite[s] = "-"
        atual[s] = hi
    final = {s: (opt[s] if limite[s] in ("saida", "trava") else minimo[s]) for s in opt}
    rf = simular(p, final)
    if not bom(rf):  # não deve acontecer; se acontecer, volta para a otimização do hls4ml
        final, rf = dict(opt), ref
    out.update(minimo=minimo, limite=limite, final=final,
               final_sim=sem_saida(rf) | {"saida_igual": rf["saida"] == ref["saida"]},
               final_camadas={cam.get(s, s): d for s, d in final.items()}, minutos=round((time.time() - t0) / 60, 1))
    return out


def relatorio():
    d = json.loads(SAIDA.read_text())
    curto = lambda n: n.replace("prj_", "").replace("_fifoopt", "")
    md = ["# Profundidade mínima das FIFOs (busca na simulação RTL)", "",
          f"Partindo da FifoDepthOptimization do hls4ml; só as FIFOs em memória; testbench com {N_IMG} imagens. "
          "Aceita a menor profundidade com o mesmo intervalo entre imagens e a mesma saída (bit a bit). Se a profundidade "
          "logo abaixo do mínimo dá saída errada, a FIFO fica com a da otimização (folga). Gerado por `busca_fifo.py`.", "",
          "| Rede | FIFO (camada que escreve) | Largura (bits) | Otimização do hls4ml | Mínimo | Abaixo do mínimo | Final |",
          "|---|---|---|---|---|---|---|"]
    for nome in redes():
        if nome not in d:
            continue
        r = d[nome]
        for s, dep in r["opt"].items():
            f = r["fifos_rtl"][s]
            md.append(f"| {curto(nome)} | {s} ({f['camada']}) | {f['largura']} | {dep} | "
                      f"{r['minimo'][s]} | {r['limite'][s]} | **{r['final'][s]}** |")
    md += ["", "Abaixo do mínimo: `lenta` = o intervalo entre imagens aumenta; `saida` = a saída muda (na simulação RTL, "
           "a saída da conv2 vira `x` quando ela fica travada); `trava` = a simulação não termina; `1 posição` = já está no "
           "mínimo (2): a FIFO em memória com 1 posição dá saída errada sempre.", "",
           "| Rede | Intervalo (ciclos) | Intervalo final | Saída final | Minutos |", "|---|---|---|---|---|"]
    for nome in redes():
        if nome in d:
            r = d[nome]
            md.append(f"| {curto(nome)} | {r['ref']['intervalo']:,} | {r['final_sim'].get('intervalo', 0):,} | "
                      f"{'igual' if r['final_sim']['saida_igual'] else 'DIFERENTE'} | {r['minutos']} |".replace(",", "."))
    (REL / "busca_fifo.md").write_text("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--redes", nargs="+", default=redes())
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--refazer", action="store_true", help="refaz redes que já estão no busca_fifo.json")
    ap.add_argument("--relatorio", action="store_true", help="só escreve relatorios/busca_fifo.md")
    args = ap.parse_args()
    if args.relatorio:
        relatorio()
        return
    TRAB.mkdir(exist_ok=True)
    feitos = json.loads(SAIDA.read_text()) if SAIDA.is_file() else {}
    nomes = [n for n in args.redes if args.refazer or n not in feitos]
    print(f"{len(nomes)} redes, {args.jobs} em paralelo ({len(feitos)} já feitas)", flush=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        fut = {ex.submit(buscar, n, sys.stdout): n for n in nomes}
        for f in as_completed(fut):
            n = fut[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                print(f"{n}: ERRO {e}", flush=True)
                continue
            with TRAVA:
                feitos = json.loads(SAIDA.read_text()) if SAIDA.is_file() else {}
                feitos[n] = r
                SAIDA.write_text(json.dumps(feitos, indent=1))
                print(f"{time.strftime('%H:%M')} {n}: opt {r['opt']} -> final {r['final']} ({r['minutos']} min)", flush=True)
    if TRAB.is_dir() and not any(TRAB.iterdir()):
        TRAB.rmdir()
    relatorio()


if __name__ == "__main__":
    main()
