#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark de escalabilidade do VMC na CPU: até onde a CPU aguenta?
==================================================================
Mede, para cada átomo de He a Ne (Slater-Jastrow com os parâmetros otimizados
pelo vmc_atomos_slater_jastrow_numba.py):

  * custo por amostra: tempo de um sweep (N movimentos + E_L) de um walker
  * var(E_L): quanto ruído cada amostra carrega
  * TEMPO PARA 1 mHa: tempo de parede para a barra de erro chegar a 1 mHa
        sigma ~ 1/sqrt(amostras)  =>  t(1 mHa) = t_medido * (sigma_medido / 1 mHa)^2
  * escalabilidade com threads (no átomo mais pesado)

Depois ajusta leis de potência em Z e extrapola para a terceira linha da
tabela periódica (Na até Ar). Esse é o argumento para GPUs: o custo para
uma precisão fixa cresce como uma potência alta de Z (a literatura de QMC
com todos os elétrons dá ~Z^5.5 a Z^6.5), e a CPU só tem alguns núcleos.

Atenção: a extrapolação para Z > 10 é uma ESTIMATIVA. Os átomos de Na a Ar
precisam dos orbitais 3s e 3p, que ainda não estão no código.

Rodar depois do vmc_atomos_slater_jastrow_numba.py (que grava parametros.json):
    python benchmark_escalabilidade_cpu.py
"""
import json
import os
import time

import numpy as np
import matplotlib
if os.name != "nt" and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numba

import vmc_atomos_slater_jastrow_numba as vmc

W, SWEEPS = (128, 200) if vmc.RAPIDO else (2048, 2000)   # amostras por medida
ALVO = 1e-3                       # precisão alvo: 1 mHa
Z_EXTRAP = {"Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
            "Kr": 36}


def fmt_tempo(s):
    for lim, div, un in ((60, 1, "s"), (3600, 60, "min"), (86400, 3600, "h"),
                         (86400 * 365, 86400, "dias")):
        if s < lim:
            return f"{s / div:.1f} {un}"
    return f"{s / (86400 * 365):.1f} anos"


def ajuste_potencia(x, y):
    """y = C x^b por mínimos quadrados em log-log. Devolve (C, b)."""
    b, logC = np.polyfit(np.log(x), np.log(y), 1)
    return float(np.exp(logC)), b


def main():
    pasta = vmc.PASTA
    arq = os.path.join(pasta, "parametros.json")
    if not os.path.exists(arq):
        raise SystemExit("Rode antes o vmc_atomos_slater_jastrow_numba.py (gera parametros.json).")
    with open(arq, encoding="utf-8") as f:
        params = json.load(f)
    nomes = [n for n in vmc.ATOMOS if n in params]

    resumo = []

    def log(txt=""):
        print(txt, flush=True)
        resumo.append(txt)

    n_threads = numba.get_num_threads()
    log("Benchmark de escalabilidade do VMC Slater-Jastrow na CPU")
    log(f"Threads: {n_threads}   amostras por medida: {W} walkers x {SWEEPS} sweeps "
        f"(+{vmc.AQUEC} de aquecimento)")
    vmc.rodar("He", params["He"]["slater_jastrow"], 1.0, 8, 10)     # compila

    log("\n átomo  Z   N   ns/sweep   var(E_L)   sigma (mHa)   t medido   t para 1 mHa")
    Z, N, custo, var, t1 = [], [], [], [], []
    for n in nomes:
        at = vmc.ATOMOS[n]
        t0 = time.perf_counter()
        r = vmc.rodar(n, params[n]["slater_jastrow"], 1.0, W, SWEEPS, semente=77)
        t = time.perf_counter() - t0
        ns_sweep = t * n_threads / (W * (SWEEPS + vmc.AQUEC)) * 1e9   # tempo de CPU por sweep
        t_alvo = t * (r.erro / ALVO) ** 2
        if not np.isfinite(r.E):
            log(f" {n:5s} resultado inválido (NaN): rode de novo a otimização deste átomo")
            continue
        Z.append(at["Z"])
        N.append(at["nu"] + at["nd"])
        custo.append(ns_sweep)
        var.append(r.var)
        t1.append(t_alvo)
        log(f" {n:5s} {at['Z']:2d}  {N[-1]:2d}   {ns_sweep:8.0f}   {r.var:8.3f}   "
            f"{1000 * r.erro:9.3f}     {t:6.2f} s   {fmt_tempo(t_alvo):>10s}")
    Z, N, custo, var, t1 = map(np.array, (Z, N, custo, var, t1))

    C_c, b_c = ajuste_potencia(N, custo)
    C_v, b_v = ajuste_potencia(Z, var)
    C_t, b_t = ajuste_potencia(Z, t1)
    log("\nAjustes de lei de potência:")
    log(f"  custo por sweep  ~ N^{b_c:.2f}")
    log(f"  var(E_L)         ~ Z^{b_v:.2f}")
    log(f"  tempo para 1 mHa ~ Z^{b_t:.2f}   (literatura, todos os elétrons: ~Z^5.5 a Z^6.5)")

    log(f"\nExtrapolação (mesma CPU, {n_threads} threads, 1 mHa de barra de erro):")
    for n, z in Z_EXTRAP.items():
        log(f"  {n:3s} (Z = {z:2d}): {fmt_tempo(C_t * z ** b_t):>12s}")
    log("  -> e isso é UMA avaliação de energia: a otimização dos parâmetros repete")
    log("     dezenas dessas rodadas, e um estudo inclui vários átomos e funções de onda.")

    # escalabilidade com threads no átomo mais pesado
    pesado = nomes[-1]
    log(f"\nEscalabilidade com threads ({pesado}, {W} walkers x {SWEEPS // 4} sweeps):")
    lista = sorted({1, 2, 4, 8, 16, 32, n_threads} & set(range(1, n_threads + 1)))
    tempos = []
    for nt in lista:
        numba.set_num_threads(nt)
        t0 = time.perf_counter()
        vmc.rodar(pesado, params[pesado]["slater_jastrow"], 1.0, W, SWEEPS // 4, semente=5)
        tempos.append(time.perf_counter() - t0)
        log(f"  {nt:2d} thread(s): {tempos[-1]:6.2f} s   speedup = {tempos[0] / tempos[-1]:.2f}x")
    numba.set_num_threads(n_threads)
    log(f"  Speedup máximo: {tempos[0] / min(tempos):.2f}x. Ele satura no número de núcleos")
    log("  FÍSICOS (hyperthreading quase não ajuda em conta pesada de ponto flutuante).")
    log("  Uma GPU roda milhares de walkers ao mesmo tempo; duas GPUs, o dobro.")

    # figura
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    nn = np.linspace(N.min(), N.max(), 50)
    ax[0].loglog(N, custo, "o")
    ax[0].loglog(nn, C_c * nn ** b_c, "k--", lw=1, label=fr"$\propto N^{{{b_c:.2f}}}$")
    ax[0].set(xlabel="número de elétrons N", ylabel="ns de CPU por sweep",
              title="(a) Custo por amostra")
    ax[0].legend()

    zz = np.linspace(Z.min(), Z.max(), 50)
    ax[1].loglog(Z, var, "o")
    ax[1].loglog(zz, C_v * zz ** b_v, "k--", lw=1, label=fr"$\propto Z^{{{b_v:.2f}}}$")
    ax[1].set(xlabel="Z", ylabel=r"var($E_L$) (Ha$^2$)", title="(b) Ruído por amostra")
    ax[1].legend()

    ze = np.linspace(Z.min(), 36, 200)
    ax[2].loglog(Z, t1, "o", label="medido (He a Ne)")
    ax[2].loglog(ze, C_t * ze ** b_t, "k--", lw=1, label=fr"ajuste $\propto Z^{{{b_t:.2f}}}$")
    for n, z in Z_EXTRAP.items():
        if n in ("Ar", "Kr"):
            ax[2].plot(z, C_t * z ** b_t, "s", color="C3")
            ax[2].annotate(n, (z, C_t * z ** b_t), textcoords="offset points", xytext=(-14, 6))
    for seg, rot in ((3600, "1 hora"), (86400, "1 dia"), (7 * 86400, "1 semana")):
        ax[2].axhline(seg, color="gray", ls=":", lw=1)
        ax[2].text(2.05, seg * 1.15, rot, color="gray", fontsize=8)
    ax[2].set(xlabel="Z", ylabel="tempo de parede (s)",
              title=f"(c) Tempo para 1 mHa na CPU ({n_threads} threads)")
    ax[2].legend(loc="lower right")
    # rótulos simples (2, 4, 10...) no eixo x logarítmico, em vez de 2x10^0
    for a, ticks in ((ax[0], [2, 3, 4, 6, 8, 10]), (ax[1], [2, 3, 4, 6, 8, 10]),
                     (ax[2], [2, 4, 6, 10, 18, 36])):
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xticks(ticks)
        a.set_xticklabels([str(t) for t in ticks])
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "fig5_escalabilidade_cpu.png"), dpi=150)

    with open(os.path.join(pasta, "benchmark.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(resumo) + "\n")
    print(f"\nFigura e resumo salvos em {pasta}")
    plt.show()


if __name__ == "__main__":
    main()
