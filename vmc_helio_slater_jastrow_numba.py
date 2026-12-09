#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VMC do átomo de hélio com função de onda Slater-Jastrow - Python + Numba (CPU)
=============================================================================
Segundo passo do projeto (cronograma, meses 5 e 6): sai do hidrogênio (1 elétron)
e vai para o hélio (2 elétrons). Agora aparece o termo de repulsão 1/r12, e com
ele a CORRELAÇÃO eletrônica, que entra na função de onda pelo fator de Jastrow.

A FÍSICA (unidades atômicas: energia em hartree, distância em bohr)
  Hamiltoniano (Eq. 6 do projeto, N = 2, Z = 2):
      H = -1/2 lap_1 - 1/2 lap_2 - Z/r1 - Z/r2 + 1/r12

  Função de onda tentativa Slater-Jastrow (Eqs. 10 e 12):
      psi(R) = D(R) * J(R)
      D(R)   = exp(-alpha r1) * exp(-alpha r2)
               (1s com spin para cima vezes 1s com spin para baixo: no estado
                fundamental do He, o determinante de Slater se fatora num
                determinante "up" 1x1 vezes um "down" 1x1)
      J(R)   = exp[u(r12)],   u(r) = a r / (1 + beta r)     (Jastrow de Padé)
      a = 1/2 garante a condição de cusp de Kato para elétrons de spins opostos:
      quando r12 -> 0, o termo 1/r12 de E_L é cancelado e E_L fica finita.

  Energia local (derivada no fim deste cabeçalho):
      E_L = (alpha - Z)(1/r1 + 1/r2) - alpha^2 + 1/r12
            - u'' - 2u'/r12 - u'^2 + alpha u' (r1 + r2)(1 - r1_hat . r2_hat)/r12
      u'  =  a / (1 + beta r)^2
      u'' = -2 a beta / (1 + beta r)^3

  Validações analíticas usadas no código:
   * Sem Jastrow (a = 0):  E(alpha) = alpha^2 - 2 Z alpha + 5 alpha/8
                           mínimo em alpha = Z - 5/16 = 27/16, E = -2.847656 Ha
                           <r12> = 35 / (16 alpha)
   * Densidade radial sem Jastrow: P(r) = 2 * 4 alpha^3 r^2 exp(-2 alpha r)
   * Referências: Hartree-Fock = -2.861680 Ha;  "exato" = -2.903724 Ha

O ALGORITMO (Metropolis, igual ao do hidrogênio)
  Cada walker é uma configuração R = (r1, r2): 6 coordenadas.
    1. propõe R' = R + passo * (número entre -1 e 1) nas 6 coordenadas
    2. aceita com probabilidade |psi(R')/psi(R)|^2
    3. depois do aquecimento, acumula E_L(R), E_L^2, r12 e os histogramas
       de r (densidade radial) e de r12 (correlação de pares)

O PARALELISMO (Numba na CPU)
  1 walker = 1 iteração de um laço prange. As iterações são independentes, então
  o Numba as distribui entre os núcleos da CPU. É o MESMO esquema que o kernel
  CUDA do hidrogênio (1 thread = 1 walker) e o mesmo gerador xorshift64*: este
  código já está pronto para virar kernel de GPU.
  Cada walker escreve só na sua própria linha dos vetores e histogramas, então
  não há condição de corrida. A soma entre walkers é feita no final.

SAÍDAS (pasta resultados/helio/)
  fig1_validacao_sem_jastrow.png   E(alpha) do VMC vs. fórmula analítica
  fig2_mapa_alpha_beta.png         E(alpha, beta) com Jastrow (otimização)
  fig3_densidade_e_correlacao.png  P(r) e P(r12), Slater x Slater-Jastrow
  fig4_desempenho_threads.png      speedup vs. número de threads
  resumo.txt                       todos os números para o relatório

Rodar no Spyder com F5 ou no terminal: python vmc_helio_slater_jastrow_numba.py

-------------------------------------------------------------------------------
DERIVAÇÃO DA ENERGIA LOCAL (para o relatório)
  Com psi = exp(f), f = -alpha r1 - alpha r2 + u(r12):
      lap_i psi / psi = lap_i f + |grad_i f|^2
  grad_1 f = -alpha r1_hat + u' r12_hat,   grad_2 f = -alpha r2_hat - u' r12_hat
  lap_1 f  = lap_2 f = -2 alpha / r_i + u'' + 2 u'/r12
  Somando e usando (r1_hat - r2_hat) . r12_hat = (r1 + r2)(1 - r1_hat . r2_hat)/r12,
  E_L = -1/2 (lap_1 + lap_2) psi / psi - Z/r1 - Z/r2 + 1/r12 dá a fórmula acima.
  O código confere essa fórmula contra um laplaciano por diferenças finitas.
-------------------------------------------------------------------------------
"""
import math
import os
import time

import numpy as np
import matplotlib
if os.name != "nt" and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")                 # sem tela (servidor): só salva as figuras
import matplotlib.pyplot as plt
import numba
from numba import njit, prange

U = np.uint64          # inteiro de 64 bits sem sinal (o gerador precisa dele)

Z_HE = 2.0
A_CUSP = 0.5           # a = 1/2: cusp elétron-elétron (spins opostos)
E_HF = -2.861680       # Hartree-Fock (limite de base completa)
E_EXATO = -2.903724    # energia não relativística "exata" do He

PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados", "helio")

# Com VMC_RAPIDO=1 (usado no CI) as simulações ficam bem menores: só verifica que o
# código roda de ponta a ponta; os números não servem para análise.
RAPIDO = os.environ.get("VMC_RAPIDO") == "1"


def tamanho(W, passos):
    """(walkers, passos) da simulação; reduzido no modo rápido."""
    return (64, 200) if RAPIDO else (W, passos)


# ---------------------------------------------------------------------------
# 1) Gerador de números aleatórios (o mesmo do código CUDA do hidrogênio)
#    Aqui o estado é passado e devolvido, em vez de ficar num vetor local.
# ---------------------------------------------------------------------------
@njit(cache=True)
def semente_inicial(z):
    """splitmix64: transforma (semente + número do walker) num estado embaralhado."""
    z = z + U(0x9E3779B97F4A7C15)
    z = (z ^ (z >> U(30))) * U(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> U(27))) * U(0x94D049BB133111EB)
    return z ^ (z >> U(31))


@njit(cache=True)
def aleatorio(s):
    """xorshift64*: devolve (novo estado, número em [0, 1))."""
    s ^= s >> U(12)
    s ^= s << U(25)
    s ^= s >> U(27)
    return s, float((s * U(0x2545F4914F6CDD1D)) >> U(11)) * (1.0 / 9007199254740992.0)


# ---------------------------------------------------------------------------
# 2) Física: log da função de onda e energia local
# ---------------------------------------------------------------------------
@njit(cache=True)
def log_psi(x1, y1, z1, x2, y2, z2, alpha, beta, a):
    """ln psi = -alpha (r1 + r2) + a r12 / (1 + beta r12)."""
    r1 = math.sqrt(x1 * x1 + y1 * y1 + z1 * z1)
    r2 = math.sqrt(x2 * x2 + y2 * y2 + z2 * z2)
    dx, dy, dz = x1 - x2, y1 - y2, z1 - z2
    r12 = math.sqrt(dx * dx + dy * dy + dz * dz)
    return -alpha * (r1 + r2) + a * r12 / (1.0 + beta * r12)


@njit(cache=True)
def energia_local(x1, y1, z1, x2, y2, z2, alpha, beta, a, Z):
    """E_L = H psi / psi, analítica (ver derivação no cabeçalho)."""
    r1 = math.sqrt(x1 * x1 + y1 * y1 + z1 * z1)
    r2 = math.sqrt(x2 * x2 + y2 * y2 + z2 * z2)
    dx, dy, dz = x1 - x2, y1 - y2, z1 - z2
    r12 = math.sqrt(dx * dx + dy * dy + dz * dz)
    cos12 = (x1 * x2 + y1 * y2 + z1 * z2) / (r1 * r2)

    d = 1.0 + beta * r12
    up = a / (d * d)                      # u'(r12)
    upp = -2.0 * a * beta / (d * d * d)   # u''(r12)
    proj = (r1 + r2) * (1.0 - cos12) / r12

    e_slater = (alpha - Z) * (1.0 / r1 + 1.0 / r2) - alpha * alpha + 1.0 / r12
    e_jastrow = -upp - 2.0 * up / r12 - up * up + alpha * up * proj
    return e_slater + e_jastrow


# ---------------------------------------------------------------------------
# 3) O VMC: cada iteração do prange é um walker independente
# ---------------------------------------------------------------------------
def _vmc(alpha, beta, a, Z, W, passos, aquec, passo, semente, nbins, rmax, r12max):
    """Roda W walkers. Devolve médias por walker e histogramas somados."""
    E_w = np.zeros(W)          # <E_L> de cada walker
    E2_w = np.zeros(W)         # <E_L^2> de cada walker (para a variância)
    r12_w = np.zeros(W)        # <r12> de cada walker
    ac_w = np.zeros(W)         # taxa de aceitação de cada walker
    h_r = np.zeros((W, nbins))     # histograma de r (os dois elétrons)
    h_r12 = np.zeros((W, nbins))   # histograma de r12
    dr = rmax / nbins
    dr12 = r12max / nbins
    n_med = passos - aquec

    for w in prange(W):
        s = semente_inicial(U(semente) + U(w))

        # configuração inicial: os dois elétrons em pontos do cubo [-1, 1]^3
        s, u = aleatorio(s); x1 = 2.0 * u - 1.0
        s, u = aleatorio(s); y1 = 2.0 * u - 1.0
        s, u = aleatorio(s); z1 = 2.0 * u - 1.0
        s, u = aleatorio(s); x2 = 2.0 * u - 1.0
        s, u = aleatorio(s); y2 = 2.0 * u - 1.0
        s, u = aleatorio(s); z2 = 2.0 * u - 1.0
        lp = log_psi(x1, y1, z1, x2, y2, z2, alpha, beta, a)

        soma_E = 0.0
        soma_E2 = 0.0
        soma_r12 = 0.0
        aceitos = 0
        for p in range(passos):
            # 1. proposta: move os dois elétrons
            s, u = aleatorio(s); nx1 = x1 + passo * (2.0 * u - 1.0)
            s, u = aleatorio(s); ny1 = y1 + passo * (2.0 * u - 1.0)
            s, u = aleatorio(s); nz1 = z1 + passo * (2.0 * u - 1.0)
            s, u = aleatorio(s); nx2 = x2 + passo * (2.0 * u - 1.0)
            s, u = aleatorio(s); ny2 = y2 + passo * (2.0 * u - 1.0)
            s, u = aleatorio(s); nz2 = z2 + passo * (2.0 * u - 1.0)
            lp_novo = log_psi(nx1, ny1, nz1, nx2, ny2, nz2, alpha, beta, a)

            # 2. aceitação: log(u) < ln |psi'/psi|^2 = 2 (ln psi' - ln psi)
            s, u = aleatorio(s)
            if u > 0.0 and math.log(u) < 2.0 * (lp_novo - lp):
                x1, y1, z1, x2, y2, z2 = nx1, ny1, nz1, nx2, ny2, nz2
                lp = lp_novo
                aceitos += 1

            # 3. medidas (só depois do aquecimento)
            if p >= aquec:
                el = energia_local(x1, y1, z1, x2, y2, z2, alpha, beta, a, Z)
                soma_E += el
                soma_E2 += el * el

                r1 = math.sqrt(x1 * x1 + y1 * y1 + z1 * z1)
                r2 = math.sqrt(x2 * x2 + y2 * y2 + z2 * z2)
                dx, dy, dz = x1 - x2, y1 - y2, z1 - z2
                r12 = math.sqrt(dx * dx + dy * dy + dz * dz)
                soma_r12 += r12

                k = int(r1 / dr)
                if k < nbins:
                    h_r[w, k] += 1.0
                k = int(r2 / dr)
                if k < nbins:
                    h_r[w, k] += 1.0
                k = int(r12 / dr12)
                if k < nbins:
                    h_r12[w, k] += 1.0

        E_w[w] = soma_E / n_med
        E2_w[w] = soma_E2 / n_med
        r12_w[w] = soma_r12 / n_med
        ac_w[w] = aceitos / passos

    # soma dos histogramas entre walkers (fora do prange: sem corrida)
    hist_r = np.zeros(nbins)
    hist_r12 = np.zeros(nbins)
    for w in range(W):
        for k in range(nbins):
            hist_r[k] += h_r[w, k]
            hist_r12[k] += h_r12[w, k]
    return E_w, E2_w, r12_w, ac_w, hist_r, hist_r12


# Duas compilações da MESMA função: sem e com paralelismo (para o benchmark).
vmc_serial = njit(_vmc)
vmc_paralelo = njit(parallel=True)(_vmc)


class Resultado:
    """Junta as saídas do VMC já reduzidas para médias com barra de erro."""

    def __init__(self, saida, W, n_med, nbins, rmax, r12max):
        E_w, E2_w, r12_w, ac_w, hist_r, hist_r12 = saida
        self.E = E_w.mean()
        self.erro = E_w.std(ddof=1) / math.sqrt(W)   # walkers independentes
        self.var = E2_w.mean() - self.E ** 2          # variância de E_L
        self.r12 = r12_w.mean()
        self.r12_erro = r12_w.std(ddof=1) / math.sqrt(W)
        self.aceitacao = ac_w.mean()
        M = W * n_med                                 # número total de amostras
        dr, dr12 = rmax / nbins, r12max / nbins
        self.r = (np.arange(nbins) + 0.5) * dr
        self.r12_grade = (np.arange(nbins) + 0.5) * dr12
        self.P_r = hist_r / (M * dr)                  # integral = 2 (elétrons)
        self.P_r12 = hist_r12 / (M * dr12)            # integral = 1 (um par)
        self.E_w = E_w


def rodar(alpha, beta, a, W, passos, passo=1.0, semente=2026,
          nbins=200, rmax=4.0, r12max=6.0, funcao=vmc_paralelo):
    aquec = passos // 10
    saida = funcao(alpha, beta, a, Z_HE, W, passos, aquec, passo, semente,
                   nbins, rmax, r12max)
    return Resultado(saida, W, passos - aquec, nbins, rmax, r12max)


# ---------------------------------------------------------------------------
# 4) Validação da energia local por diferenças finitas
# ---------------------------------------------------------------------------
def checar_energia_local(alpha, beta, a, n=200, h=1e-4, semente=7):
    """Compara E_L analítica com -1/2 lap(psi)/psi numérico + potencial."""
    rng = np.random.default_rng(semente)
    erro_max = 0.0
    for _ in range(n):
        R = rng.normal(scale=0.8, size=6)
        lp0 = log_psi(*R, alpha, beta, a)
        lap = 0.0
        for k in range(6):
            Rp, Rm = R.copy(), R.copy()
            Rp[k] += h
            Rm[k] -= h
            lap += (math.exp(log_psi(*Rp, alpha, beta, a) - lp0)
                    + math.exp(log_psi(*Rm, alpha, beta, a) - lp0) - 2.0) / h ** 2
        r1 = np.linalg.norm(R[:3])
        r2 = np.linalg.norm(R[3:])
        r12 = np.linalg.norm(R[:3] - R[3:])
        e_num = -0.5 * lap - Z_HE / r1 - Z_HE / r2 + 1.0 / r12
        e_ana = energia_local(*R, alpha, beta, a, Z_HE)
        erro_max = max(erro_max, abs(e_num - e_ana) / max(1.0, abs(e_ana)))
    return erro_max


def main():
    os.makedirs(PASTA, exist_ok=True)
    resumo = []

    def log(txt=""):
        print(txt)
        resumo.append(txt)

    n_threads = numba.get_num_threads()
    log("VMC do hélio - Slater-Jastrow - Numba CPU")
    log(f"Threads disponíveis para o Numba: {n_threads}")
    log("Compilando (a primeira chamada demora alguns segundos)...")
    rodar(1.7, 0.3, A_CUSP, 8, 20, funcao=vmc_paralelo)
    rodar(1.7, 0.3, A_CUSP, 8, 20, funcao=vmc_serial)

    # -----------------------------------------------------------------------
    # A) Energia local analítica vs. diferenças finitas
    # -----------------------------------------------------------------------
    log("\n[A] Checagem da energia local (analítica x diferenças finitas)")
    for (al, be, a) in [(1.6875, 0.0, 0.0), (1.8, 0.35, A_CUSP), (2.0, 0.8, A_CUSP)]:
        err = checar_energia_local(al, be, a)
        log(f"    alpha={al:.4f} beta={be:.2f} a={a:.1f}: erro relativo máximo = {err:.1e}")

    # -----------------------------------------------------------------------
    # B) Validação sem Jastrow: E(alpha) = alpha^2 - 27 alpha / 8
    # -----------------------------------------------------------------------
    W_val, P_val = tamanho(2048, 4000)
    log(f"\n[B] Sem Jastrow (só Slater): {W_val} walkers x {P_val} passos")
    log(" alpha    E (VMC)                analítico   <r12> VMC   35/(16 alpha)  aceitação")
    alphas = [1.4, 1.5, 1.6, 27 / 16, 1.8, 1.9, 2.0]
    E_val, err_val = [], []
    for al in alphas:
        res = rodar(al, 0.0, 0.0, W_val, P_val)
        E_val.append(res.E)
        err_val.append(res.erro)
        log(f" {al:.4f}   {res.E:.5f} +- {res.erro:.5f}   {al**2 - 27 * al / 8:.5f}"
            f"    {res.r12:.4f}      {35 / (16 * al):.4f}        {res.aceitacao:.2f}")

    a_plot = np.linspace(1.3, 2.1, 200)
    plt.figure(figsize=(6, 4))
    plt.plot(a_plot, a_plot ** 2 - 27 * a_plot / 8, "k",
             label=r"analítico: $\alpha^2 - 27\alpha/8$")
    plt.errorbar(alphas, E_val, err_val, fmt="o", label="VMC (Numba)")
    plt.axhline(E_EXATO, color="gray", ls=":", label=f"exato {E_EXATO}")
    plt.xlabel(r"$\alpha$ (carga efetiva)")
    plt.ylabel("E (hartree)")
    plt.title("Hélio sem Jastrow: validação do VMC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA, "fig1_validacao_sem_jastrow.png"), dpi=150)

    # -----------------------------------------------------------------------
    # C) Otimização de (alpha, beta) com Jastrow por varredura em grade
    # -----------------------------------------------------------------------
    W_opt, P_opt = tamanho(2048, 4000)
    grade_a = np.round(np.arange(1.70, 2.001, 0.05), 3)
    grade_b = np.round(np.arange(0.10, 0.701, 0.10), 3)
    log(f"\n[C] Slater-Jastrow: varredura em {len(grade_a)} x {len(grade_b)} pontos "
        f"({W_opt} walkers x {P_opt} passos cada)")
    mapa_E = np.zeros((len(grade_b), len(grade_a)))
    mapa_var = np.zeros_like(mapa_E)
    t0 = time.perf_counter()
    for j, be in enumerate(grade_b):
        for i, al in enumerate(grade_a):
            res = rodar(al, be, A_CUSP, W_opt, P_opt)
            mapa_E[j, i] = res.E
            mapa_var[j, i] = res.var
    log(f"    tempo da varredura: {time.perf_counter() - t0:.1f} s")
    j_min, i_min = np.unravel_index(np.argmin(mapa_E), mapa_E.shape)
    a_opt, b_opt = grade_a[i_min], grade_b[j_min]
    log(f"    mínimo da grade: alpha = {a_opt:.2f}, beta = {b_opt:.2f}, "
        f"E = {mapa_E[j_min, i_min]:.5f}")

    plt.figure(figsize=(6, 4.5))
    cs = plt.contourf(grade_a, grade_b, mapa_E, levels=20, cmap="viridis")
    plt.colorbar(cs, label="E (hartree)")
    plt.plot(a_opt, b_opt, "r*", ms=14, label="mínimo")
    plt.xlabel(r"$\alpha$")
    plt.ylabel(r"$\beta$")
    plt.title("Hélio Slater-Jastrow: $E(\\alpha, \\beta)$")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA, "fig2_mapa_alpha_beta.png"), dpi=150)

    # -----------------------------------------------------------------------
    # D) Rodadas longas: Slater ótimo x Slater-Jastrow ótimo
    # -----------------------------------------------------------------------
    W_fin, P_fin = tamanho(4096, 20000)
    log(f"\n[D] Rodadas finais: {W_fin} walkers x {P_fin} passos "
        f"= {W_fin * (P_fin - P_fin // 10) / 1e6:.0f} milhões de amostras")
    res_S = rodar(27 / 16, 0.0, 0.0, W_fin, P_fin, semente=11)
    res_SJ = rodar(a_opt, b_opt, A_CUSP, W_fin, P_fin, semente=11)

    log("                     E (Ha)                 var(E_L)   <r12>")
    log(f" Slater (a=27/16)    {res_S.E:.5f} +- {res_S.erro:.5f}   {res_S.var:.4f}"
        f"     {res_S.r12:.4f}")
    log(f" Slater-Jastrow      {res_SJ.E:.5f} +- {res_SJ.erro:.5f}   {res_SJ.var:.4f}"
        f"     {res_SJ.r12:.4f}")
    log(f" Hartree-Fock        {E_HF:.5f}")
    log(f" Exato               {E_EXATO:.5f}")
    e_corr = E_EXATO - E_HF
    log(f"\n Energia de correlação (exato - HF) = {e_corr:.5f} Ha")
    log(f" Erro Slater-Jastrow vs exato        = {res_SJ.E - E_EXATO:+.5f} Ha "
        f"({100 * (res_SJ.E - E_EXATO) / abs(E_EXATO):.2f} %)")
    log(f" Fração da correlação recuperada      = "
        f"{100 * (E_HF - res_SJ.E) / (E_HF - E_EXATO):.0f} % (relativo ao HF)")
    log(f" Variância de E_L caiu {res_S.var / res_SJ.var:.1f}x com o Jastrow "
        "(função de onda mais próxima da exata)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(res_S.r, res_S.P_r, label="Slater")
    ax1.plot(res_SJ.r, res_SJ.P_r, label="Slater-Jastrow")
    ax1.plot(res_S.r, 8 * (27 / 16) ** 3 * res_S.r ** 2 * np.exp(-2 * (27 / 16) * res_S.r),
             "k--", lw=1, label=r"analítico $2\cdot4\alpha^3r^2e^{-2\alpha r}$")
    ax1.set_xlabel("r (bohr)")
    ax1.set_ylabel(r"$P(r) = 4\pi r^2 \rho(r)$")
    ax1.set_title("Densidade eletrônica radial")
    ax1.legend()

    ax2.plot(res_S.r12_grade, res_S.P_r12, label="Slater (sem correlação explícita)")
    ax2.plot(res_SJ.r12_grade, res_SJ.P_r12, label="Slater-Jastrow")
    ax2.fill_between(res_SJ.r12_grade, res_S.P_r12, res_SJ.P_r12,
                     where=res_S.P_r12 > res_SJ.P_r12, color="C3", alpha=0.25,
                     label="buraco de Coulomb")
    ax2.set_xlabel(r"$r_{12}$ (bohr)")
    ax2.set_ylabel(r"$P(r_{12})$")
    ax2.set_title("Distribuição da distância entre os elétrons")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA, "fig3_densidade_e_correlacao.png"), dpi=150)

    # -----------------------------------------------------------------------
    # E) Desempenho: serial x paralelo e escalabilidade com o nº de threads
    # -----------------------------------------------------------------------
    W_b, P_b = tamanho(2048, 10000)
    amostras = W_b * P_b
    log(f"\n[E] Desempenho ({W_b} walkers x {P_b} passos = {amostras / 1e6:.0f} M passos)")
    t0 = time.perf_counter()
    res_ser = rodar(a_opt, b_opt, A_CUSP, W_b, P_b, funcao=vmc_serial)
    t_serial = time.perf_counter() - t0
    log(f"    serial (njit)          : {t_serial:7.2f} s  "
        f"{amostras / t_serial / 1e6:6.1f} M passos/s")

    lista_threads = sorted({1, 2, 4, 8, 16, 32, n_threads} & set(range(1, n_threads + 1)))
    tempos = []
    for nt in lista_threads:
        numba.set_num_threads(nt)
        t0 = time.perf_counter()
        res_par = rodar(a_opt, b_opt, A_CUSP, W_b, P_b, funcao=vmc_paralelo)
        tempos.append(time.perf_counter() - t0)
        log(f"    paralelo, {nt:2d} thread(s) : {tempos[-1]:7.2f} s  "
            f"{amostras / tempos[-1] / 1e6:6.1f} M passos/s  "
            f"speedup = {t_serial / tempos[-1]:5.2f}x")
    numba.set_num_threads(n_threads)
    log(f"    serial e paralelo dão a mesma energia? "
        f"{np.allclose(res_ser.E_w, res_par.E_w, rtol=0, atol=1e-12)} "
        "(mesma semente por walker => mesma cadeia)")

    plt.figure(figsize=(6, 4))
    plt.plot(lista_threads, [t_serial / t for t in tempos], "o-", label="medido")
    plt.plot(lista_threads, lista_threads, "k--", lw=1, label="ideal")
    plt.xlabel("número de threads")
    plt.ylabel("speedup em relação ao serial")
    plt.title("VMC do hélio com Numba: escalabilidade na CPU")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA, "fig4_desempenho_threads.png"), dpi=150)

    with open(os.path.join(PASTA, "resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(resumo) + "\n")
    print(f"\nFiguras e resumo salvos em {PASTA}")
    plt.show()


if __name__ == "__main__":
    main()

# EXERCÍCIOS / PRÓXIMOS PASSOS
#  1. Faça a = 0.25 (cusp de spins paralelos) e veja a energia piorar: o cusp
#     certo para o He (spins opostos) é a = 1/2.
#  2. Troque a varredura em grade por um minimizador (ex.: gradiente estocástico
#     ou correlated sampling) e refine alpha e beta.
#  3. Lítio: 3 elétrons, orbitais 1s e 2s, determinante "up" 2x2. É o primeiro
#     átomo em que o determinante de Slater não se fatora em orbitais isolados.
#  4. Porte o laço do prange para @cuda.jit (1 thread = 1 walker), como no
#     vmc_hidrogenio_gpu.py, e compare com os tempos do item [E].
