#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VMC de átomos leves (He até Ne) com função de onda Slater-Jastrow - Numba (CPU)
====================================================================================
Terceiro passo do projeto (cronograma, mês 7): generaliza o código do hélio para
N elétrons. A novidade é o DETERMINANTE DE SLATER: a partir do lítio, dois
elétrons de mesmo spin ocupam orbitais diferentes (1s e 2s) e a função de onda
precisa ser antissimétrica (princípio de Pauli). O hélio continua aqui como
teste de regressão: tem que reproduzir o vmc_helio_slater_jastrow_numba.py.

A FÍSICA (unidades atômicas)
  Hamiltoniano (Eq. 6 do projeto):
      H = sum_i [-1/2 lap_i - Z/r_i] + sum_{i<j} 1/r_ij

  Função de onda Slater-Jastrow (Eqs. 10 e 12):
      psi(R) = D_up(R) * D_down(R) * J(R)
      D_s = det[ phi_j(r_k) ]  (k = elétrons de spin s, j = orbitais ocupados)
      J   = exp[ sum_{i<j} a_ij r_ij / (1 + beta r_ij) ]
      a_ij = 1/2 (spins opostos) ou 1/4 (spins iguais): condições de cusp de Kato.

  Orbitais (tipo Slater; um expoente zeta por camada: 1s, 2s e 2p):
      1s = exp(-z1 r)      2s = r exp(-z2 r)      2p_c = c exp(-z3 r), c = x, y, z
  Configurações do estado fundamental: cada spin ocupa os primeiros orbitais
  da lista 1s, 2s, 2px, 2py, 2pz (regra de Hund: a 2p enche primeiro com up):
      He 1s^2            up: 1s                  down: 1s
      Li 1s^2 2s         up: 1s 2s               down: 1s
      Be 1s^2 2s^2       up: 1s 2s               down: 1s 2s
      B  ... 2p^1        up: 1s 2s 2px           down: 1s 2s
      C  ... 2p^2        up: 1s 2s 2px 2py       down: 1s 2s
      N  ... 2p^3        up: 1s 2s 2px 2py 2pz   down: 1s 2s
      O  ... 2p^4        up: (5 orbitais)        down: 1s 2s 2px
      F  ... 2p^5        up: (5 orbitais)        down: 1s 2s 2px 2py
      Ne ... 2p^6        up: (5 orbitais)        down: (5 orbitais)

O DETERMINANTE (fórmulas usadas no código, com A[k, j] = phi_j(r_k))
  * Mover o elétron k para r':  D'/D = sum_j phi_j(r') Ainv[j, k]
    (só a linha k muda, e det é linear em cada linha)
  * Gradiente:   grad_k D / D = sum_j grad phi_j(r_k) Ainv[j, k]
  * Laplaciano:  lap_k  D / D = sum_j lap  phi_j(r_k) Ainv[j, k]
  * Derivada no expoente zeta_j: d ln D / d zeta_j = sum_k dphi_j(r_k)/dzeta Ainv[j, k]
  Energia local, com G_i = grad_i ln J e L_i = lap_i ln J:
      E_L = -1/2 sum_i [ lap_i D/D + L_i + |G_i|^2 + 2 (grad_i D/D) . G_i ] + V

O ALGORITMO
  * Metropolis movendo UM elétron por vez (essencial com vários elétrons: o
    passo ideal para um elétron de caroço 1s é bem menor que para um 2s/2p).
    Durante o aquecimento, o passo de cada elétron é ajustado para ~50% de
    aceitação; depois fica fixo (para não violar o balanço detalhado).
  * Otimização dos parâmetros (zetas e beta) por Stochastic Reconfiguration:
        f_p = <E_L O_p> - <E_L><O_p>,   O_p = d ln psi / d p
        S_pq = <O_p O_q> - <O_p><O_q>
        p <- p - tau S^{-1} f
    Substitui a varredura em grade do hélio, que não escala para 3-4 parâmetros.

SAÍDAS (pasta resultados/atomos/)
  fig1_energias.png            erro (E - E_exato) de HF, Slater e Slater-Jastrow
  fig2_densidade_radial.png    P(r) de cada átomo: estrutura de camadas K e L
  fig3_correlacao_pares.png    P(r_ij) de pares de spins iguais e opostos
  fig4_otimizacao.png          convergência da otimização (SR)
  resumo.txt                   todos os números para o relatório

Rodar: python vmc_atomos_slater_jastrow_numba.py            (He até Ne)
       python vmc_atomos_slater_jastrow_numba.py Li Be       (só alguns)
"""
import json
import math
import os
import sys
import time

import numpy as np
import matplotlib
if os.name != "nt" and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")                 # sem tela (servidor): só salva as figuras
import matplotlib.pyplot as plt
from numba import njit, prange

U = np.uint64
PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados", "atomos")

TIPO = {"1s": 0, "2s": 1, "2px": 2, "2py": 3, "2pz": 4}
ORBITAIS = ("1s", "2s", "2px", "2py", "2pz")     # ordem de ocupação
GRUPOS = ("1s", "2s", "2p")                      # os três 2p dividem o mesmo zeta


def _atomo(Z, nu, nd, zeta0, E_HF, E_exato):
    """Spin up ocupa os nu primeiros orbitais de ORBITAIS; spin down, os nd primeiros
    (regra de Hund: a camada 2p é preenchida primeiro com spin up)."""
    orbitais = ORBITAIS[:max(nu, nd)]
    return dict(Z=Z, nu=nu, nd=nd, orbitais=orbitais,
                grupos=GRUPOS[:len(zeta0)], zeta0=zeta0, E_HF=E_HF, E_exato=E_exato)


# zeta0: chute inicial dos expoentes (1s, 2s, 2p), próximos dos de Clementi-Raimondi.
# Referências: Hartree-Fock (limite de base completa) e energia não relativística exata.
ATOMOS = {
    "He": _atomo(2, 1, 1, (1.6875,), -2.861680, -2.903724),
    "Li": _atomo(3, 2, 1, (2.69, 0.64), -7.432727, -7.478060),
    "Be": _atomo(4, 2, 2, (3.68, 0.96), -14.573023, -14.667356),
    "B": _atomo(5, 3, 2, (4.68, 1.29, 1.21), -24.529061, -24.653910),
    "C": _atomo(6, 4, 2, (5.67, 1.61, 1.57), -37.688619, -37.845000),
    "N": _atomo(7, 5, 2, (6.67, 1.92, 1.92), -54.400934, -54.589200),
    "O": _atomo(8, 5, 3, (7.66, 2.25, 2.23), -74.809398, -75.067300),
    "F": _atomo(9, 5, 4, (8.65, 2.56, 2.55), -99.409349, -99.733900),
    "Ne": _atomo(10, 5, 5, (9.64, 2.88, 2.88), -128.547098, -128.937600),
}


def tipos_e_grupos(at):
    """Vetores para o Numba: tipo de cada orbital e índice do seu zeta em params."""
    tipos = np.array([TIPO[o] for o in at["orbitais"]], dtype=np.int64)
    izeta = np.array([GRUPOS.index(o[:2]) for o in at["orbitais"]], dtype=np.int64)
    return tipos, izeta

# Tamanho das simulações. Com VMC_RAPIDO=1 (usado no CI) tudo fica bem menor: só
# verifica que o código roda de ponta a ponta, os números não servem para análise
# (e sobrescrevem os arquivos em resultados/atomos).
RAPIDO = os.environ.get("VMC_RAPIDO") == "1"
if RAPIDO:
    W_OPT, SWEEPS_OPT, ITER_OPT = 128, 100, 10
    W_FIN, SWEEPS_FIN = 256, 400
    AQUEC = 50
else:
    W_OPT, SWEEPS_OPT, ITER_OPT = 1024, 400, 60     # cada iteração da otimização
    W_FIN, SWEEPS_FIN = 4096, 4000                   # rodadas finais
    AQUEC = 300                                      # sweeps de aquecimento


# ---------------------------------------------------------------------------
# 1) Gerador de números aleatórios (o mesmo do hidrogênio e do hélio)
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
# 2) Orbitais, determinante e Jastrow
# ---------------------------------------------------------------------------
@njit(cache=True)
def orbital(tipo, zeta, x, y, z):
    """Valor, gradiente, laplaciano e d/dzeta de um orbital tipo Slater.
    tipo: 0 = 1s, 1 = 2s, 2/3/4 = 2p_x/2p_y/2p_z."""
    r = math.sqrt(x * x + y * y + z * z)
    e = math.exp(-zeta * r)
    if tipo == 0:                                   # 1s = e^{-zeta r}
        v = e
        dr = -zeta * e                              # d phi / dr
        gx, gy, gz = dr * x / r, dr * y / r, dr * z / r
        lap = (zeta * zeta - 2.0 * zeta / r) * e
    elif tipo == 1:                                 # 2s = r e^{-zeta r}
        v = r * e
        dr = (1.0 - zeta * r) * e
        gx, gy, gz = dr * x / r, dr * y / r, dr * z / r
        lap = (zeta * zeta * r - 4.0 * zeta + 2.0 / r) * e
    else:                                           # 2p_c = c e^{-zeta r}, c = x, y ou z
        c = x if tipo == 2 else (y if tipo == 3 else z)
        v = c * e
        gx = -zeta * x * c / r * e
        gy = -zeta * y * c / r * e
        gz = -zeta * z * c / r * e
        if tipo == 2:
            gx += e
        elif tipo == 3:
            gy += e
        else:
            gz += e
        lap = c * (zeta * zeta - 4.0 * zeta / r) * e
    return v, gx, gy, gz, lap, -r * v               # d phi / d zeta = -r phi


@njit(cache=True)
def inverter(M, Minv, n, T):
    """Minv = M^-1 por Gauss-Jordan com pivoteamento parcial (n x n).
    T é uma área de trabalho n x 2n. Devolve (ln|det M|, sinal de det M)."""
    for i in range(n):
        for j in range(n):
            T[i, j] = M[i, j]
            T[i, n + j] = 1.0 if i == j else 0.0
    logdet = 0.0
    sinal = 1.0
    for c in range(n):
        p = c
        melhor = abs(T[c, c])
        for i in range(c + 1, n):
            if abs(T[i, c]) > melhor:
                melhor = abs(T[i, c])
                p = i
        if melhor == 0.0:
            return -np.inf, 0.0
        if p != c:
            for j in range(2 * n):
                T[c, j], T[p, j] = T[p, j], T[c, j]
            sinal = -sinal
        piv = T[c, c]
        if piv < 0.0:
            sinal = -sinal
        logdet += math.log(abs(piv))
        for j in range(2 * n):
            T[c, j] /= piv
        for i in range(n):
            if i != c:
                f = T[i, c]
                if f != 0.0:
                    for j in range(2 * n):
                        T[i, j] -= f * T[c, j]
    for i in range(n):
        for j in range(n):
            Minv[i, j] = T[i, n + j]
    return logdet, sinal


@njit(cache=True)
def montar(pos, nu, nd, tipos, izeta, params, A, Ainv, T):
    """Monta as matrizes de Slater (up e down) e suas inversas a partir do zero."""
    logdet = 0.0
    sinal = 1.0
    for sp in range(2):
        n = nu if sp == 0 else nd
        off = 0 if sp == 0 else nu
        for k in range(n):
            for j in range(n):
                A[sp, k, j] = orbital(tipos[j], params[izeta[j]],
                                      pos[off + k, 0], pos[off + k, 1], pos[off + k, 2])[0]
        if n > 0:
            ld, sg = inverter(A[sp], Ainv[sp], n, T)
            logdet += ld
            sinal *= sg
    return logdet, sinal


@njit(cache=True)
def coef_cusp(i, j, nu, fj):
    """a_ij: 1/4 para spins iguais, 1/2 para spins opostos (fj = 0 desliga o Jastrow)."""
    if (i < nu) == (j < nu):
        return 0.25 * fj
    return 0.5 * fj


@njit(cache=True)
def log_jastrow(pos, nu, beta, fj):
    N = pos.shape[0]
    soma = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            dx = pos[i, 0] - pos[j, 0]
            dy = pos[i, 1] - pos[j, 1]
            dz = pos[i, 2] - pos[j, 2]
            r = math.sqrt(dx * dx + dy * dy + dz * dz)
            soma += coef_cusp(i, j, nu, fj) * r / (1.0 + beta * r)
    return soma


@njit(cache=True)
def energia_local(pos, nu, nd, Z, tipos, izeta, params, fj, Ainv, O):
    """Devolve (E_L, T_L, V) e preenche O[p] = d ln psi / d p.
    Parâmetros: params = [zeta_1s, zeta_2s, zeta_2p (os que existirem), beta]."""
    N = nu + nd
    ib = params.shape[0] - 1                        # índice do beta
    beta = params[ib]
    for p in range(ib + 1):
        O[p] = 0.0
    T_L = 0.0
    V = 0.0
    for i in range(N):
        sp = 0 if i < nu else 1
        n = nu if sp == 0 else nd
        k = i if sp == 0 else i - nu
        x, y, z = pos[i, 0], pos[i, 1], pos[i, 2]
        V -= Z / math.sqrt(x * x + y * y + z * z)

        # parte de Slater: grad_i D / D e lap_i D / D
        gDx = gDy = gDz = lapD = 0.0
        for j in range(n):
            v, gx, gy, gz, lap, dz = orbital(tipos[j], params[izeta[j]], x, y, z)
            c = Ainv[sp, j, k]
            gDx += gx * c
            gDy += gy * c
            gDz += gz * c
            lapD += lap * c
            O[izeta[j]] += dz * c

        # parte de Jastrow: G_i = grad_i ln J,  L_i = lap_i ln J
        gJx = gJy = gJz = lapJ = 0.0
        for l in range(N):
            if l == i:
                continue
            dx, dy, dz = x - pos[l, 0], y - pos[l, 1], z - pos[l, 2]
            r = math.sqrt(dx * dx + dy * dy + dz * dz)
            a = coef_cusp(i, l, nu, fj)
            d = 1.0 + beta * r
            up = a / (d * d)                        # u'(r)
            upp = -2.0 * a * beta / (d * d * d)     # u''(r)
            gJx += up * dx / r
            gJy += up * dy / r
            gJz += up * dz / r
            lapJ += upp + 2.0 * up / r
            if l > i:
                V += 1.0 / r
                O[ib] += -a * r * r / (d * d)       # d u / d beta

        lap_psi = (lapD + lapJ + gJx * gJx + gJy * gJy + gJz * gJz
                   + 2.0 * (gDx * gJx + gDy * gJy + gDz * gJz))
        T_L -= 0.5 * lap_psi
    return T_L + V, T_L, V


# ---------------------------------------------------------------------------
# 3) O VMC: cada iteração do prange é um walker independente
# ---------------------------------------------------------------------------
@njit(parallel=True, cache=True)
def vmc(Z, nu, nd, tipos, izeta, params, fj, W, sweeps, aquec, semente, nbins, rmax, r12max):
    N = nu + nd
    npar = params.shape[0]
    nmax = max(nu, nd)
    E_w = np.zeros(W)
    E2_w = np.zeros(W)
    T_w = np.zeros(W)
    V_w = np.zeros(W)
    O_w = np.zeros((W, npar))
    EO_w = np.zeros((W, npar))
    OO_w = np.zeros((W, npar, npar))
    ac_w = np.zeros(W)
    h_r = np.zeros((W, nbins))
    h_par = np.zeros((W, nbins))     # pares de spins iguais
    h_anti = np.zeros((W, nbins))    # pares de spins opostos
    dr = rmax / nbins
    dr12 = r12max / nbins

    for w in prange(W):
        pos = np.empty((N, 3))
        A = np.zeros((2, nmax, nmax))
        Ainv = np.zeros((2, nmax, nmax))
        T = np.empty((nmax, 2 * nmax))
        O = np.empty(npar)
        linha = np.empty(nmax)
        passo = np.ones(N)
        ac_e = np.zeros(N)

        s = semente_inicial(U(semente) + U(w))
        for i in range(N):
            for c in range(3):
                s, u = aleatorio(s)
                pos[i, c] = 2.0 * u - 1.0
        montar(pos, nu, nd, tipos, izeta, params, A, Ainv, T)
        beta = params[npar - 1]

        sE = sE2 = sT = sV = 0.0
        aceitos = 0
        for p in range(aquec + sweeps):
            # um sweep = uma tentativa de movimento para cada elétron
            for i in range(N):
                sp = 0 if i < nu else 1
                n = nu if sp == 0 else nd
                k = i if sp == 0 else i - nu
                s, u = aleatorio(s); nx = pos[i, 0] + passo[i] * (2.0 * u - 1.0)
                s, u = aleatorio(s); ny = pos[i, 1] + passo[i] * (2.0 * u - 1.0)
                s, u = aleatorio(s); nz = pos[i, 2] + passo[i] * (2.0 * u - 1.0)

                # razão dos determinantes: só a linha k muda
                R = 0.0
                for j in range(n):
                    linha[j] = orbital(tipos[j], params[izeta[j]], nx, ny, nz)[0]
                    R += linha[j] * Ainv[sp, j, k]

                # variação do ln J: só os pares que envolvem o elétron i
                dJ = 0.0
                for l in range(N):
                    if l == i:
                        continue
                    a = coef_cusp(i, l, nu, fj)
                    dx, dy, dz = nx - pos[l, 0], ny - pos[l, 1], nz - pos[l, 2]
                    rn = math.sqrt(dx * dx + dy * dy + dz * dz)
                    dx, dy, dz = pos[i, 0] - pos[l, 0], pos[i, 1] - pos[l, 1], pos[i, 2] - pos[l, 2]
                    ro = math.sqrt(dx * dx + dy * dy + dz * dz)
                    dJ += a * (rn / (1.0 + beta * rn) - ro / (1.0 + beta * ro))

                # aceitação: |psi'/psi|^2 = R^2 exp(2 dJ)
                s, u = aleatorio(s)
                if R != 0.0 and u > 0.0 and math.log(u) < 2.0 * (math.log(abs(R)) + dJ):
                    pos[i, 0], pos[i, 1], pos[i, 2] = nx, ny, nz
                    for j in range(n):
                        A[sp, k, j] = linha[j]
                    inverter(A[sp], Ainv[sp], n, T)
                    ac_e[i] += 1.0
                    if p >= aquec:
                        aceitos += 1

            if p < aquec:
                # ajuste do passo de cada elétron para ~50% de aceitação
                if (p + 1) % 10 == 0:
                    for i in range(N):
                        taxa = ac_e[i] / 10.0
                        passo[i] *= min(2.0, max(0.5, (taxa + 0.02) / 0.5))
                        ac_e[i] = 0.0
                if p == aquec - 1:
                    montar(pos, nu, nd, tipos, izeta, params, A, Ainv, T)  # limpa arredondamento
                continue

            # medidas
            el, tl, vl = energia_local(pos, nu, nd, Z, tipos, izeta, params, fj, Ainv, O)
            sE += el
            sE2 += el * el
            sT += tl
            sV += vl
            for a1 in range(npar):
                O_w[w, a1] += O[a1]
                EO_w[w, a1] += el * O[a1]
                for a2 in range(npar):
                    OO_w[w, a1, a2] += O[a1] * O[a2]
            for i in range(N):
                r = math.sqrt(pos[i, 0] ** 2 + pos[i, 1] ** 2 + pos[i, 2] ** 2)
                b = int(r / dr)
                if b < nbins:
                    h_r[w, b] += 1.0
                for l in range(i + 1, N):
                    dx, dy, dz = pos[i, 0] - pos[l, 0], pos[i, 1] - pos[l, 1], pos[i, 2] - pos[l, 2]
                    b = int(math.sqrt(dx * dx + dy * dy + dz * dz) / dr12)
                    if b < nbins:
                        if (i < nu) == (l < nu):
                            h_par[w, b] += 1.0
                        else:
                            h_anti[w, b] += 1.0

        E_w[w] = sE / sweeps
        E2_w[w] = sE2 / sweeps
        T_w[w] = sT / sweeps
        V_w[w] = sV / sweeps
        for a1 in range(npar):
            O_w[w, a1] /= sweeps
            EO_w[w, a1] /= sweeps
            for a2 in range(npar):
                OO_w[w, a1, a2] /= sweeps
        ac_w[w] = aceitos / (sweeps * N)

    return (E_w, E2_w, T_w, V_w, O_w, EO_w, OO_w, ac_w,
            h_r.sum(axis=0), h_par.sum(axis=0), h_anti.sum(axis=0))


class Resultado:
    """Médias com barra de erro, gradiente da energia e matriz S do SR."""

    def __init__(self, saida, at, W, sweeps, nbins, rmax, r12max):
        E_w, E2_w, T_w, V_w, O_w, EO_w, OO_w, ac_w, h_r, h_par, h_anti = saida
        nu, nd = at["nu"], at["nd"]
        self.E = E_w.mean()
        self.erro = E_w.std(ddof=1) / math.sqrt(W)    # walkers independentes
        self.var = E2_w.mean() - self.E ** 2
        self.T = T_w.mean()
        self.V = V_w.mean()
        self.virial = -self.V / self.T                # = 2 para a função exata
        self.aceitacao = ac_w.mean()
        Om = O_w.mean(axis=0)
        self.f = EO_w.mean(axis=0) - self.E * Om      # metade do gradiente de E
        self.S = OO_w.mean(axis=0) - np.outer(Om, Om)
        M = W * sweeps
        dr, dr12 = rmax / nbins, r12max / nbins
        n_par = nu * (nu - 1) // 2 + nd * (nd - 1) // 2
        n_anti = nu * nd
        self.r = (np.arange(nbins) + 0.5) * dr
        self.r12 = (np.arange(nbins) + 0.5) * dr12
        self.P_r = h_r / (M * dr)                                     # integral = N
        self.P_par = h_par / (M * n_par * dr12) if n_par else None    # integral = 1
        self.P_anti = h_anti / (M * n_anti * dr12)                    # integral = 1


def rodar(nome, params, fj, W, sweeps, semente=2026, aquec=AQUEC,
          nbins=200, rmax=5.0, r12max=8.0):
    at = ATOMOS[nome]
    tipos, izeta = tipos_e_grupos(at)
    saida = vmc(float(at["Z"]), at["nu"], at["nd"], tipos, izeta,
                np.asarray(params, dtype=np.float64),
                float(fj), W, sweeps, aquec, semente, nbins, rmax, r12max)
    return Resultado(saida, at, W, sweeps, nbins, rmax, r12max)


# ---------------------------------------------------------------------------
# 4) Validação: E_L e d ln psi / d p contra diferenças finitas
# ---------------------------------------------------------------------------
def log_psi(pos, at, tipos, izeta, params, fj):
    nmax = max(at["nu"], at["nd"])
    A = np.zeros((2, nmax, nmax))
    Ainv = np.zeros((2, nmax, nmax))
    T = np.empty((nmax, 2 * nmax))
    ld, sg = montar(pos, at["nu"], at["nd"], tipos, izeta, params, A, Ainv, T)
    return ld + log_jastrow(pos, at["nu"], params[-1], fj), sg, Ainv


def checar(nome, params, fj, n=50, h=1e-4, semente=7):
    """Erro relativo máximo de E_L e de O_p (analíticos x diferenças finitas)."""
    at = ATOMOS[nome]
    tipos, izeta = tipos_e_grupos(at)
    params = np.asarray(params, dtype=np.float64)
    N, Z = at["nu"] + at["nd"], at["Z"]
    rng = np.random.default_rng(semente)
    err_E = err_O = 0.0
    O = np.empty(len(params))
    for _ in range(n):
        pos = rng.normal(scale=1.0, size=(N, 3))
        lp0, sg0, Ainv = log_psi(pos, at, tipos, izeta, params, fj)
        lap = 0.0
        for i in range(N):
            for c in range(3):
                for sgn in (1.0, -1.0):
                    q = pos.copy()
                    q[i, c] += sgn * h
                    lp, sg, _ = log_psi(q, at, tipos, izeta, params, fj)
                    lap += sg * sg0 * math.exp(lp - lp0)
                lap -= 2.0
        lap /= h * h
        V = -Z * np.sum(1.0 / np.linalg.norm(pos, axis=1))
        for i in range(N):
            for j in range(i + 1, N):
                V += 1.0 / np.linalg.norm(pos[i] - pos[j])
        e_num = -0.5 * lap + V
        e_ana = energia_local(pos, at["nu"], at["nd"], float(Z), tipos, izeta, params,
                              float(fj), Ainv, O)[0]
        err_E = max(err_E, abs(e_num - e_ana) / max(1.0, abs(e_ana)))
        for p in range(len(params)):
            pp, pm = params.copy(), params.copy()
            pp[p] += h
            pm[p] -= h
            o_num = (log_psi(pos, at, tipos, izeta, pp, fj)[0]
                     - log_psi(pos, at, tipos, izeta, pm, fj)[0]) / (2 * h)
            err_O = max(err_O, abs(o_num - O[p]) / max(1.0, abs(O[p])))
    return err_E, err_O


# ---------------------------------------------------------------------------
# 5) Otimização por Stochastic Reconfiguration
# ---------------------------------------------------------------------------
def otimizar(nome, p0, fj, ativos, iters=ITER_OPT, W=W_OPT, sweeps=SWEEPS_OPT,
             tau=0.2, passo_max=0.1, beta_min=0.1, semente=500):
    """Devolve (parâmetros finais, histórico de E). Os parâmetros finais são a média
    do último terço das iterações, para suavizar o ruído estatístico.

    Cuidados para a otimização não divergir nos átomos maiores:
      * o passo inteiro é reescalado para |dp| <= passo_max: cortar componente por
        componente muda a DIREÇÃO do passo e pode subir a energia;
      * deslocamento diagonal de 1% em S (regulariza a inversão);
      * beta >= beta_min: com beta -> 0, u(r) = a r cresce sem limite e, com muitos
        pares, exp(sum a r_ij) vence o decaimento dos orbitais (psi não normalizável)."""
    p = np.array(p0, dtype=np.float64)
    norb = len(p) - 1
    hist_E, hist_erro, hist_p = [], [], []
    for it in range(iters):
        res = rodar(nome, p, fj, W, sweeps, semente=semente + it)
        hist_E.append(res.E)
        hist_erro.append(res.erro)
        hist_p.append(p.copy())
        S = res.S[np.ix_(ativos, ativos)]
        S = S + 1e-2 * np.diag(np.diag(S)) + 1e-6 * np.eye(len(ativos))
        dp = -tau * np.linalg.solve(S, res.f[ativos])
        maior = np.max(np.abs(dp))
        if maior > passo_max:
            dp *= passo_max / maior
        p[ativos] += dp
        p[:norb] = np.maximum(p[:norb], 0.05)
        if fj > 0.0:
            p[norb] = max(p[norb], beta_min)
    p_final = np.mean(hist_p[-(iters // 3):], axis=0)
    return p_final, np.array(hist_E), np.array(hist_erro)


def fmt_params(at, p, com_beta=True):
    txt = ", ".join(f"zeta_{o}={z:.4f}" for o, z in zip(at["grupos"], p[:-1]))
    return txt + (f", beta={p[-1]:.4f}" if com_beta else "")


def main():
    nomes = sys.argv[1:] or list(ATOMOS)
    for nome in nomes:
        if nome not in ATOMOS:
            sys.exit(f"Átomo desconhecido: {nome}. Opções: {', '.join(ATOMOS)}")
    os.makedirs(PASTA, exist_ok=True)
    resumo = []

    def log(txt=""):
        print(txt, flush=True)
        resumo.append(txt)

    log("VMC Slater-Jastrow para átomos leves - Numba CPU")
    log(f"Otimização: {ITER_OPT} iterações de SR com {W_OPT} walkers x {SWEEPS_OPT} sweeps")
    log(f"Rodadas finais: {W_FIN} walkers x {SWEEPS_FIN} sweeps (+{AQUEC} de aquecimento)")
    t_total = time.perf_counter()
    dados = {}

    for nome in nomes:
        at = ATOMOS[nome]
        nz = len(at["zeta0"])                     # número de expoentes zeta
        conf = "up: " + " ".join(at["orbitais"][:at["nu"]]) + " | down: " + \
            " ".join(at["orbitais"][:at["nd"]])
        log(f"\n{'=' * 78}\n{nome} (Z = {at['Z']}, {at['nu'] + at['nd']} elétrons; {conf})\n{'=' * 78}")
        t0 = time.perf_counter()

        # [A] checagem das derivadas analíticas
        p_teste = np.array(list(at["zeta0"]) + [0.4])
        eE, eO = checar(nome, p_teste, 1.0)
        log(f"[A] E_L e d ln psi/dp vs diferenças finitas: erro rel. máx = {eE:.1e} e {eO:.1e}")

        # [B] só Slater: otimiza os zetas (Jastrow desligado)
        p0 = np.array(list(at["zeta0"]) + [0.0])
        pS, _, _ = otimizar(nome, p0, 0.0, list(range(nz)))
        log(f"[B] Slater otimizado: {fmt_params(at, pS, com_beta=False)}")

        # [C] Slater-Jastrow: otimiza zetas e beta juntos
        p0 = pS.copy()
        p0[-1] = 0.5
        pSJ, histSJ, errSJ = otimizar(nome, p0, 1.0, list(range(nz + 1)))
        log(f"[C] Slater-Jastrow otimizado: {fmt_params(at, pSJ)}")

        # [D] rodadas finais
        rS = rodar(nome, pS, 0.0, W_FIN, SWEEPS_FIN, semente=11)
        rSJ = rodar(nome, pSJ, 1.0, W_FIN, SWEEPS_FIN, semente=11)
        log("[D]                  E (Ha)                  var(E_L)  -V/T    aceitação")
        for rot, r in (("Slater        ", rS), ("Slater-Jastrow", rSJ)):
            log(f"    {rot}   {r.E:11.5f} +- {r.erro:.5f}   {r.var:7.4f}  "
                f"{r.virial:.4f}   {r.aceitacao:.2f}")
        log(f"    Hartree-Fock     {at['E_HF']:11.5f}")
        log(f"    Exato            {at['E_exato']:11.5f}")
        log(f"    Erro Slater-Jastrow vs exato = {1000 * (rSJ.E - at['E_exato']):+.2f} mHa "
            f"({100 * (rSJ.E - at['E_exato']) / abs(at['E_exato']):.2f} %)")
        # Comparar com o HF só faz sentido se o nosso Slater chegar perto do HF; com
        # um zeta por camada (base mínima) ele fica acima, mais ainda a partir do C.
        log(f"    Erro da base mínima (Slater VMC - HF)  = {1000 * (rS.E - at['E_HF']):+.1f} mHa")
        log(f"    Ganho do Jastrow (Slater - SJ)         = {1000 * (rS.E - rSJ.E):+.1f} mHa "
            f"(correlação total exata: {1000 * (at['E_HF'] - at['E_exato']):.1f} mHa)")
        log(f"    Variância de E_L caiu {rS.var / rSJ.var:.1f}x com o Jastrow")
        log(f"    tempo: {time.perf_counter() - t0:.1f} s")
        dados[nome] = dict(S=rS, SJ=rSJ, histSJ=histSJ, errSJ=errSJ, pS=pS, pSJ=pSJ)

    log(f"\nTempo total: {time.perf_counter() - t_total:.1f} s")

    # parâmetros otimizados (usados pelo benchmark_escalabilidade_cpu.py);
    # junta com os de rodadas anteriores para não apagar átomos não rodados agora
    arq = os.path.join(PASTA, "parametros.json")
    salvos = {}
    if os.path.exists(arq):
        with open(arq, encoding="utf-8") as f:
            salvos = json.load(f)
    for n in nomes:
        salvos[n] = dict(slater=dados[n]["pS"].tolist(), slater_jastrow=dados[n]["pSJ"].tolist(),
                         E_SJ=dados[n]["SJ"].E, erro_SJ=dados[n]["SJ"].erro)
    with open(arq, "w", encoding="utf-8") as f:
        json.dump(salvos, f, indent=2)

    # -----------------------------------------------------------------------
    # Figuras
    # -----------------------------------------------------------------------
    x = np.arange(len(nomes))
    larg = 0.27
    plt.figure(figsize=(7, 4.5))
    erros_HF = [1000 * (ATOMOS[n]["E_HF"] - ATOMOS[n]["E_exato"]) for n in nomes]
    erros_S = [1000 * (dados[n]["S"].E - ATOMOS[n]["E_exato"]) for n in nomes]
    erros_SJ = [1000 * (dados[n]["SJ"].E - ATOMOS[n]["E_exato"]) for n in nomes]
    plt.bar(x - larg, erros_S, larg, yerr=[1000 * dados[n]["S"].erro for n in nomes],
            label="VMC Slater")
    plt.bar(x, erros_HF, larg, label="Hartree-Fock (limite)")
    plt.bar(x + larg, erros_SJ, larg, yerr=[1000 * dados[n]["SJ"].erro for n in nomes],
            label="VMC Slater-Jastrow")
    plt.xticks(x, nomes)
    plt.ylabel(r"$E - E_{\mathrm{exato}}$ (mHa)")
    plt.title("Erro da energia do estado fundamental")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA, "fig1_energias.png"), dpi=150)

    plt.figure(figsize=(7, 4.5))
    for n in nomes:
        r = dados[n]["SJ"]
        plt.plot(r.r, r.P_r, label=f"{n} (N = {ATOMOS[n]['nu'] + ATOMOS[n]['nd']})")
    plt.xlabel("r (bohr)")
    plt.ylabel(r"$P(r) = 4\pi r^2 \rho(r)$")
    plt.title("Densidade eletrônica radial (Slater-Jastrow): camadas K e L")
    plt.xlim(0, 5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA, "fig2_densidade_radial.png"), dpi=150)

    fig, axs = plt.subplots(1, len(nomes), figsize=(4.2 * len(nomes), 3.8), squeeze=False)
    for ax, n in zip(axs[0], nomes):
        dS, dSJ = dados[n]["S"], dados[n]["SJ"]
        ax.plot(dSJ.r12, dSJ.P_anti, "C0", label="spins opostos (SJ)")
        ax.plot(dS.r12, dS.P_anti, "C0--", lw=1, label="spins opostos (Slater)")
        if dSJ.P_par is not None:
            ax.plot(dSJ.r12, dSJ.P_par, "C3", label="spins iguais (SJ)")
            ax.plot(dS.r12, dS.P_par, "C3--", lw=1, label="spins iguais (Slater)")
        ax.set_title(n)
        ax.set_xlabel(r"$r_{ij}$ (bohr)")
        ax.set_xlim(0, 8)
    axs[0][0].set_ylabel(r"$P(r_{ij})$ por par")
    axs[0][-1].legend(fontsize=8)
    fig.suptitle("Distribuição das distâncias entre pares: buraco de Fermi e de Coulomb")
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA, "fig3_correlacao_pares.png"), dpi=150)

    plt.figure(figsize=(7, 4.5))
    for n in nomes:
        h = dados[n]["histSJ"]
        plt.errorbar(np.arange(len(h)), 1000 * (h - ATOMOS[n]["E_exato"]),
                     1000 * dados[n]["errSJ"], fmt="o-", ms=3, label=n)
    plt.xlabel("iteração do SR")
    plt.ylabel(r"$E - E_{\mathrm{exato}}$ (mHa)")
    plt.title("Otimização Slater-Jastrow (Stochastic Reconfiguration)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA, "fig4_otimizacao.png"), dpi=150)

    with open(os.path.join(PASTA, "resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(resumo) + "\n")
    print(f"\nFiguras e resumo salvos em {PASTA}")
    plt.show()


if __name__ == "__main__":
    main()

# PRÓXIMOS PASSOS
#  1. Jastrow elétron-núcleo: um termo exp[-sum_i c r_i/(1 + d r_i)] corrige os
#     orbitais perto do núcleo e reduz bastante a variância.
#  2. Be: o 2s^2 tem quase-degenerescência com 2p^2. Uma função com dois
#     determinantes (1s^2 2s^2 + c 1s^2 2p^2) recupera muito mais correlação.
#  3. Sherman-Morrison: atualizar Ainv em O(n^2) no lugar de inverter de novo
#     (irrelevante para n <= 3, essencial para átomos maiores).
#  4. Portar o laço do prange para @cuda.jit (1 thread = 1 walker).
