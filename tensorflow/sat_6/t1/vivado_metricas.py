"""Refaz só a síntese do Vivado de projetos já sintetizados pelo HLS e grava relatórios extras.

Não roda o HLS de novo (usa o Verilog de myproject_prj/solution1/syn/verilog) e não sobrescreve
vivado_synth.rpt nem vivado_timing.rpt: tudo vai para <projeto>/vivado_extra/. Usa as mesmas
opções do vivado_synth.tcl (synth_design + opt_design), então a área deve bater com a de antes.

Relatórios gravados em vivado_extra/:
- util.rpt          utilização total (para conferir com o vivado_synth.rpt)
- util_hier.rpt     utilização por camada (report_utilization -hierarchical)
- power.rpt         potência estimada, total e por camada (vectorless, toggle padrão de 12,5%)
- timing.rpt        timing (report_timing_summary)
- ram.rpt           cada memória e onde foi parar (BRAM, LUTRAM, SRL): pesos x FIFOs
- design_analysis.rpt  níveis de lógica e fan-out dos caminhos críticos
- post_synth.dcp    checkpoint, para gerar outros relatórios sem sintetizar de novo

python vivado_metricas.py t1_projects/prj_t1_4_io_stream_fps16271_Resource
python vivado_metricas.py $(cat vivado_metricas_projetos.txt) --jobs 3 > logs/vivado_metricas.log 2>&1
python vivado_metricas.py "t1_projects/prj_*" --resumo relatorios_t1_projects/vivado_extra.csv

--resumo não roda o Vivado: lê os vivado_extra/ que já existem e grava um CSV com potência
(total, dinâmica, estática) e LUT, FF, BRAM e potência por tipo de bloco (conv1, conv2, dense,
relu, pad, fifo...), somando as instâncias de primeiro nível do myproject.
"""

import argparse
import glob
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PASTA = "vivado_extra"

TCL = """\
source project.tcl
catch {{set_param general.maxThreads {threads}}}
file mkdir {pasta}
add_files ${{project_name}}_prj/solution1/syn/verilog
set f [open {pasta}/clock.xdc w]
puts $f "create_clock -period $clock_period -name ap_clk \\[get_ports ap_clk\\]"
close $f
read_xdc {pasta}/clock.xdc
synth_design -top ${{project_name}} -part $part
opt_design -retarget -propconst -sweep -bram_power_opt -shift_register_opt
write_checkpoint -force {pasta}/post_synth.dcp
report_utilization -file {pasta}/util.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file {pasta}/util_hier.rpt
report_timing_summary -max_paths 10 -file {pasta}/timing.rpt
report_power -hierarchical_depth 3 -file {pasta}/power.rpt
report_ram_utilization -file {pasta}/ram.rpt
report_design_analysis -logic_level_distribution -file {pasta}/design_analysis.rpt
exit
"""


def rodar(pasta, threads, timeout, forcar):
    if not (pasta / "myproject_prj" / "solution1" / "syn" / "verilog").is_dir():
        return pasta.name, "sem Verilog do HLS"
    if (pasta / PASTA / "power.rpt").is_file() and not forcar:
        return pasta.name, "já existia"
    (pasta / PASTA).mkdir(exist_ok=True)
    tcl = pasta / PASTA / "metricas.tcl"
    tcl.write_text(TCL.format(threads=threads, pasta=PASTA))
    inicio = time.time()
    try:
        with open(pasta / PASTA / "vivado.log", "w") as log:
            proc = subprocess.run(
                ["vivado", "-mode", "batch", "-nojournal", "-nolog", "-source", f"{PASTA}/metricas.tcl"],
                cwd=pasta, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        status = "ok" if proc.returncode == 0 and (pasta / PASTA / "power.rpt").is_file() \
            else f"erro (código {proc.returncode}, ver {PASTA}/vivado.log)"
    except subprocess.TimeoutExpired:
        status = f"timeout ({timeout} s)"
    return pasta.name, f"{status}, {(time.time() - inicio) / 60:.1f} min"


def bloco(instancia):
    """Tipo de bloco de uma instância de primeiro nível do myproject."""
    nome = instancia.lower()
    for chave, tipo in (("pointwise", "conv2"), ("conv_2d", "conv1"), ("dense", "dense"), ("relu", "relu"),
                        ("zeropad", "pad"), ("linear", "linear"), ("pooling", "pool"), ("normalize", "bn"),
                        ("_out_u", "fifo"), ("fifo", "fifo")):
        if chave in nome:
            return tipo
    return "outro"


def linhas_nivel1(texto, inicio):
    """Linhas de tabela logo abaixo do topo (instâncias com dois espaços de recuo) após `inicio`."""
    if inicio not in texto:
        return []
    saida = []
    for linha in texto.rsplit(inicio, 1)[1].splitlines():  # a última ocorrência: a primeira é o sumário
        if not linha.startswith("|"):
            continue
        campos = [c for c in linha.split("|")[1:-1]]
        if campos and campos[0].startswith("   ") and not campos[0].startswith("     "):
            saida.append([c.strip() for c in campos])
    return saida


def resumir(pasta):
    extra = pasta / PASTA
    pot = (extra / "power.rpt").read_text()
    hier = (extra / "util_hier.rpt").read_text()
    linha = {"projeto": pasta.name}
    for chave, campo in (("Total On-Chip Power (W)", "pot_total_w"), ("Dynamic (W)", "pot_dinamica_w"),
                         ("Device Static (W)", "pot_estatica_w")):
        for l in pot.splitlines():
            if l.startswith(f"| {chave}"):
                linha[campo] = float(l.split("|")[2])
                break
    for nome, valor in linhas_nivel1(pot, "By Hierarchy"):
        campo = f"pot_{bloco(nome)}_w"
        linha[campo] = linha.get(campo, 0.0) + float(valor)
    for campos in linhas_nivel1(hier, "Utilization by Hierarchy"):
        tipo = bloco(campos[0])
        lut, ff, r36, r18 = (float(campos[i] or 0) for i in (2, 6, 7, 8))
        for sufixo, v in (("lut", lut), ("ff", ff), ("bram", r36 + r18 / 2)):
            linha[f"{sufixo}_{tipo}"] = linha.get(f"{sufixo}_{tipo}", 0.0) + v
    return linha


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("projetos", nargs="+", help="pastas de projeto (aceita glob entre aspas)")
    ap.add_argument("--resumo", help="só lê os vivado_extra/ existentes e grava este CSV")
    ap.add_argument("--jobs", type=int, default=1, help="projetos em paralelo. Padrão: 1")
    ap.add_argument("--max-threads", type=int, default=1, help="set_param general.maxThreads. Padrão: 1")
    ap.add_argument("--timeout", type=int, default=3 * 3600, help="segundos por projeto. Padrão: 3 h")
    ap.add_argument("--forcar", action="store_true", help="refaz projetos que já têm vivado_extra/power.rpt")
    args = ap.parse_args()

    pastas = sorted({Path(p) for padrao in args.projetos for p in (glob.glob(padrao) or [padrao])})
    pastas = [p for p in pastas if p.is_dir()]
    if not pastas:
        print("Nenhuma pasta de projeto encontrada.")
        return

    if args.resumo:
        import pandas as pd

        linhas = [resumir(p) for p in pastas if (p / PASTA / "power.rpt").is_file()]
        pd.DataFrame(linhas).to_csv(args.resumo, index=False)
        print(f"{len(linhas)} projetos com vivado_extra/ -> {args.resumo}")
        return

    print(f"{len(pastas)} projetos, {args.jobs} em paralelo", flush=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        futuros = [ex.submit(rodar, p, args.max_threads, args.timeout, args.forcar) for p in pastas]
        for f in futuros:
            nome, status = f.result()
            print(f"{nome}: {status}", flush=True)


if __name__ == "__main__":
    main()
