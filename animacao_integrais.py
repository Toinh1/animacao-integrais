#!/usr/bin/env python3
"""
Demonstração em animação da integral definida como limite de somas de Riemann
(extremos esquerdos) e do seu cálculo pelo Teorema Fundamental do Cálculo.

Cobre as integrais definidas da lista (questões 11 a 16). Para cada uma gera um
vídeo MP4 com as etapas:
  1. enunciado e gráfico da função, com a área sombreada
  2. partição do intervalo em partes iguais
  3. retângulos para n = 2, 4, 8, 32 e 128, com Sn e erro
  4. limite: a soma tende à área exata
  5. Teorema Fundamental do Cálculo: F(b) - F(a)

Requisitos:
  pip install matplotlib numpy imageio-ffmpeg

Uso:
  python3 animacao_integrais.py 14        # gera videos/questao_14.mp4
  python3 animacao_integrais.py 11 16     # gera as questões 11 e 16
  python3 animacao_integrais.py todas     # gera as questões 11 a 16
"""

import math
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation  # noqa: E402
import shutil  # noqa: E402

# Sem ffmpeg no PATH (comum no Windows): usa o binário do pacote imageio-ffmpeg
if not shutil.which("ffmpeg"):
    import imageio_ffmpeg
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

# Cores no mesmo estilo do vídeo de referência (fundo escuro, teal, amarelo)
BG = "#0b1a2e"
GRID = "#1e3350"
TXT = "#f2f5f7"
MUTED = "#8fa3b8"
TEAL = "#2bb3a8"
CORAL = "#e8745a"
YELLOW = "#f5c542"
ACCENT = "#5ee6d8"

NS = [2, 4, 8, 32, 128]  # quantidades de retângulos mostradas
FPS = 24
LINE_PT = 0.58 * 5.76 * 72  # altura útil do painel de texto, em pontos

CAPS_RIEMANN = [
    "Somamos as áreas: base × altura de cada retângulo.",
    "Mais partições: a largura de cada retângulo diminui.",
    "O erro de aproximação diminui.",
    "A soma se aproxima cada vez mais da área real.",
    "Quando n cresce, a soma tende ao valor exato.",
]

QUESTOES = {
    11: dict(
        expr=r"$\int_{0}^{2}(3x^{2}+2x-1)\,dx$",
        fl=r"f(x)=3x^{2}+2x-1",
        ab_txt="[0, 2]",
        a=0.0, b=2.0,
        f=lambda x: 3 * x**2 + 2 * x - 1,
        xt=[0, 1, 2], xtl=["0", "1", "2"],
        ftc=[r"$F(x)=x^{3}+x^{2}-x$", r"$F(2)=8+4-2=10$", r"$F(0)=0$", r"$F(2)-F(0)=10$"],
        exato_val=10.0, exato_tex="10", sinal=False,
    ),
    12: dict(
        expr=r"$\int_{-1}^{2}(2x-3)\,dx$",
        fl=r"f(x)=2x-3",
        ab_txt="[-1, 2]",
        a=-1.0, b=2.0,
        f=lambda x: 2 * x - 3,
        xt=[-1, 0, 1, 2], xtl=["-1", "0", "1", "2"],
        ftc=[r"$F(x)=x^{2}-3x$", r"$F(2)=4-6=-2$", r"$F(-1)=1+3=4$", r"$F(2)-F(-1)=-2-4=-6$"],
        exato_val=-6.0, exato_tex="-6", sinal=True,
    ),
    13: dict(
        expr=r"$\int_{1}^{4}\sqrt{x}\,dx$",
        fl=r"f(x)=\sqrt{x}",
        ab_txt="[1, 4]",
        a=1.0, b=4.0,
        f=lambda x: np.sqrt(x),
        xt=[1, 2, 3, 4], xtl=["1", "2", "3", "4"],
        ftc=[r"$F(x)=\frac{2}{3}x^{3/2}$", r"$F(4)=\frac{2}{3}\cdot 8=\frac{16}{3}$",
             r"$F(1)=\frac{2}{3}$", r"$F(4)-F(1)=\frac{14}{3}$"],
        exato_val=14 / 3, exato_tex=r"\frac{14}{3}", sinal=False,
    ),
    14: dict(
        expr=r"$\int_{1}^{2}\left(\frac{4}{x^{2}}+\frac{1}{x}\right)dx$",
        fl=r"f(x)=\frac{4}{x^{2}}+\frac{1}{x}",
        ab_txt="[1, 2]",
        a=1.0, b=2.0,
        f=lambda x: 4 / x**2 + 1 / x,
        xt=[1, 2], xtl=["1", "2"],
        ftc=[r"$F(x)=-\frac{4}{x}+\ln x$", r"$F(2)=-2+\ln 2$", r"$F(1)=-4+\ln 1=-4$",
             r"$F(2)-F(1)=2+\ln 2$"],
        exato_val=2 + math.log(2), exato_tex=r"2+\ln 2", sinal=False,
    ),
    15: dict(
        expr=r"$\int_{0}^{1}(2e^{x}+3x^{2})\,dx$",
        fl=r"f(x)=2e^{x}+3x^{2}",
        ab_txt="[0, 1]",
        a=0.0, b=1.0,
        f=lambda x: 2 * np.exp(x) + 3 * x**2,
        xt=[0, 1], xtl=["0", "1"],
        ftc=[r"$F(x)=2e^{x}+x^{3}$", r"$F(1)=2e+1$", r"$F(0)=2$", r"$F(1)-F(0)=2e-1$"],
        exato_val=2 * math.e - 1, exato_tex="2e-1", sinal=False,
    ),
    16: dict(
        expr=r"$\int_{0}^{\pi/2}(2\sin x+3\cos x)\,dx$",
        fl=r"f(x)=2\sin x+3\cos x",
        ab_txt="[0, π/2]",
        a=0.0, b=math.pi / 2,
        f=lambda x: 2 * np.sin(x) + 3 * np.cos(x),
        xt=[0, math.pi / 4, math.pi / 2], xtl=["0", "π/4", "π/2"],
        ftc=[r"$F(x)=-2\cos x+3\sin x$", r"$F(\frac{\pi}{2})=0+3=3$", r"$F(0)=-2+0=-2$",
             r"$F(\frac{\pi}{2})-F(0)=5$"],
        exato_val=5.0, exato_tex="5", sinal=False,
    ),
}


# ----------------------------------------------------------------------------
# Funções auxiliares
# ----------------------------------------------------------------------------
def num(v):
    """Número para o texto: inteiro sem casas decimais, senão 4 casas com vírgula."""
    if abs(v - round(v)) < 1e-12:
        return str(int(round(v)))
    return f"{v:.4f}".replace(".", ",")


def br(v, nd=4):
    """Número com nd casas decimais e vírgula (formato brasileiro)."""
    return f"{v:.{nd}f}".replace(".", ",")


def smooth(t):
    """Suavização (ease-in-out) para as transições."""
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def soma_riemann(q, n):
    """Soma de Riemann com extremos esquerdos. Devolve (Sn, dx, xs_esq, alturas)."""
    a, b = q["a"], q["b"]
    dx = (b - a) / n
    xl = a + dx * np.arange(n)
    h = q["f"](xl)
    return float(h.sum() * dx), dx, xl, h


def verifica(num_q, q):
    """Confere o valor exato com uma soma do ponto médio com muitos retângulos."""
    n = 400_000
    a, b = q["a"], q["b"]
    dx = (b - a) / n
    xm = a + (np.arange(n) + 0.5) * dx
    aprox = float(np.sum(q["f"](xm)) * dx)
    assert abs(aprox - q["exato_val"]) < 1e-5, (num_q, aprox, q["exato_val"])


def limites(q):
    a, b = q["a"], q["b"]
    L = b - a
    ys = q["f"](np.linspace(a, b, 800))
    lo = min(0.0, float(ys.min()))
    hi = max(0.0, float(ys.max()))
    span = hi - lo
    return (a - 0.08 * L, b + 0.08 * L), (lo - 0.12 * span, hi + 0.18 * span)


def estilo(ax, q):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_xticks(q["xt"])
    ax.set_xticklabels(q["xtl"])
    ax.axhline(0, color=MUTED, lw=1)


def curva(ax, q, frac=1.0, preench=0.0):
    """Desenha f(x) de a até a + frac*(b-a), com área sombreada opcional."""
    a, b, f = q["a"], q["b"], q["f"]
    xe = a + (b - a) * frac
    xs = np.linspace(a, xe, 500)
    ys = f(xs)
    if preench > 0:
        ax.fill_between(xs, 0, ys, where=ys >= 0, color=TEAL, alpha=preench, interpolate=True)
        ax.fill_between(xs, 0, ys, where=ys < 0, color=CORAL, alpha=preench, interpolate=True)
    if frac > 0.02:
        ax.plot(xs, ys, color=YELLOW, lw=2.6)
        ax.annotate("f(x)", xy=(xe, float(f(xe))), xytext=(-34, 8),
                    textcoords="offset points", color=YELLOW, fontsize=11)


def barras(ax, q, n, k, yl):
    """Retângulos com extremo esquerdo; mostra só os k primeiros."""
    sn, dx, xl, h = soma_riemann(q, n)
    cores = [TEAL if v >= 0 else CORAL for v in h]
    ax.bar(xl[:k], h[:k], width=dx, align="edge", color=cores[:k],
           edgecolor=BG, linewidth=0.8, alpha=0.95)
    return sn, dx


def painel(tx, itens):
    """Escreve linhas no painel da direita: (texto, cor, tamanho[, peso])."""
    y = 0.97
    for item in itens:
        texto, cor, tam = item[0], item[1], item[2]
        peso = item[3] if len(item) > 3 else "normal"
        tx.text(0.0, y, texto, color=cor, fontsize=tam, fontweight=peso,
                va="top", transform=tx.transAxes)
        y -= tam * 1.9 / LINE_PT


# ----------------------------------------------------------------------------
# Cenas
# ----------------------------------------------------------------------------
def timeline():
    seq = [("intro", 48, None), ("particao", 36, None)]
    seq += [("riemann", 60, n) for n in NS]
    seq += [("limite", 48, None), ("ftc", 96, None), ("final", 72, None)]
    return seq


def cena(ax, tx, cap, q, kind, p, arg, yl):
    a, b = q["a"], q["b"]
    exato = q["exato_val"]

    if kind == "intro":
        curva(ax, q, frac=smooth(min(1.0, p / 0.6)),
              preench=0.5 * min(1.0, max(0.0, (p - 0.6) / 0.3)))
        area = "Área = ?" if p < 0.85 else r"Área = $\int_{a}^{b} f(x)\,dx$"
        painel(tx, [
            (q["expr"], ACCENT, 15, "bold"),
            ("", TXT, 6),
            (f"${q['fl']}$", TXT, 14),
            (f"Intervalo: {q['ab_txt']}", TXT, 13),
            ("", TXT, 6),
            (area, YELLOW, 16, "bold"),
        ])
        cap.set_text(f"Qual é a área entre a curva e o eixo x em {q['ab_txt']}?"
                     if not q["sinal"] else
                     "Atenção: a parte abaixo do eixo x conta como negativa.")

    elif kind == "particao":
        curva(ax, q, 1.0, 0.12)
        for xv in np.linspace(a, b, 5):
            ax.axvline(xv, color=ACCENT, ls=":", lw=1.2, alpha=max(0.05, p))
        painel(tx, [
            ("Dividimos o intervalo", TXT, 15, "bold"),
            ("em n partes iguais", TXT, 14),
            ("", TXT, 6),
            (r"$\Delta x = \dfrac{b-a}{n}$", ACCENT, 16),
            ("", TXT, 6),
            ("Exemplo: n = 4", TXT, 14),
            (f"Intervalo: {q['ab_txt']}", MUTED, 12),
        ])
        cap.set_text("Dividimos o intervalo em partes iguais e construímos retângulos.")

    elif kind == "riemann":
        n = arg
        frac = min(1.0, p / 0.8)
        k = min(n, max(1, math.ceil(frac * n)))
        curva(ax, q, 1.0, 0.12)
        sn, dx = barras(ax, q, n, k, yl)
        if p > 0.05 and n <= 8:  # seta do Δx só quando os retângulos são largos o bastante
            y0 = yl[0] + 0.07 * (yl[1] - yl[0])
            ax.annotate("", xy=(a + dx, y0), xytext=(a, y0),
                        arrowprops=dict(arrowstyle="<->", color=TXT, lw=1.2))
            ax.text(a + dx / 2, y0 + 0.04 * (yl[1] - yl[0]), r"$\Delta x$",
                    color=TXT, ha="center", fontsize=12)
        itens = [
            (f"n = {n}", TXT, 16, "bold"),
            (f"Δx = (b − a)/n = {br(dx)}", TXT, 13),
            (r"$x_i = a + (i-1)\,\Delta x$", MUTED, 12),
            (r"$S_n=\sum_{i=1}^{n} f(x_i)\,\Delta x$", MUTED, 12),
            ("", TXT, 6),
        ]
        if p >= 0.8:
            itens += [
                (f"$S_n = {br(sn)}$", YELLOW, 16, "bold"),
                (f"Erro = {br(abs(sn - exato))}", MUTED, 13),
            ]
        else:
            itens += [("$S_n$ = …", MUTED, 14)]
        painel(tx, itens)
        cap.set_text(CAPS_RIEMANN[NS.index(n)])

    elif kind == "limite":
        curva(ax, q, 1.0, 0.12)
        barras(ax, q, NS[-1], NS[-1], yl)
        itens = [
            (r"$\lim_{n\to\infty}\sum_{i=1}^{n} f(x_i)\,\Delta x$", ACCENT, 12),
            (r"$=\int_{a}^{b} f(x)\,dx$", ACCENT, 12),
            ("", TXT, 4),
        ]
        for i, n in enumerate(NS):
            if p >= 0.1 + 0.6 * i / len(NS):
                sn, _, _, _ = soma_riemann(q, n)
                itens.append((f"$S_{{{n}}}$ = {br(sn)}", TXT, 13))
        if p >= 0.85:
            itens += [
                ("", TXT, 6),
                (f"Exata: $= {q['exato_tex']}$ ≈ {br(exato)}", YELLOW, 14, "bold"),
            ]
        painel(tx, itens)
        cap.set_text("No limite, a soma de Riemann é a integral definida.")

    elif kind == "ftc":
        curva(ax, q, 1.0, 0.5)
        for xv in (a, b):
            ax.axvline(xv, color=ACCENT, ls="--", lw=1)
        linhas = q["ftc"]
        cont = min(len(linhas), int(p * len(linhas)) + 1)
        itens = [
            ("Teorema Fundamental do Cálculo", ACCENT, 14, "bold"),
            (r"$\int_{a}^{b} f(x)\,dx = F(b) - F(a)$", TXT, 13),
            ("", TXT, 6),
        ]
        for j, linha in enumerate(linhas[:cont]):
            cor = YELLOW if (cont == len(linhas) and j == len(linhas) - 1) else TXT
            itens.append((linha, cor, 14, "bold" if cor == YELLOW else "normal"))
        painel(tx, itens)
        cap.set_text("Teorema Fundamental do Cálculo: usamos uma primitiva F.")

    elif kind == "final":
        curva(ax, q, 1.0, 0.5)
        s128, _, _, _ = soma_riemann(q, NS[-1])
        itens = [
            ("Resultado", ACCENT, 15, "bold"),
            (f"$\\int_{{a}}^{{b}} f(x)\\,dx = {q['exato_tex']}$", TXT, 15),
            (f"≈ {br(exato)}", YELLOW, 22, "bold"),
            ("", TXT, 6),
            (f"$S_{{{NS[-1]}}}$ = {br(s128)} (aproximação)", MUTED, 12),
        ]
        if q["sinal"]:
            itens.append(("Área líquida (com sinal).", MUTED, 11))
            itens.append(("Trecho abaixo do eixo: negativo.", MUTED, 11))
        painel(tx, itens)
        if q["sinal"]:
            cap.set_text(f"Área líquida = {num(exato)} u.a.")
        else:
            cap.set_text(f"Área exata = {num(exato)} u.a.")


# ----------------------------------------------------------------------------
# Montagem do vídeo
# ----------------------------------------------------------------------------
def gerar(num_q, caminho):
    q = QUESTOES[num_q]
    verifica(num_q, q)
    xl, yl = limites(q)

    fig = plt.figure(figsize=(10.24, 5.76), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.07, 0.22, 0.55, 0.58])
    tx = fig.add_axes([0.66, 0.22, 0.31, 0.58])
    tx.axis("off")
    fig.text(0.06, 0.93, "CÁLCULO 1  /  INTEGRAL DEFINIDA",
             color=ACCENT, fontsize=11, fontweight="bold")
    fig.text(0.06, 0.875, f"Questão {num_q}: da soma dos retângulos à área exata",
             color=TXT, fontsize=18, fontweight="bold")
    fig.text(0.06, 0.06, "Somas de Riemann  •  extremos esquerdos  •  função contínua",
             color=MUTED, fontsize=9)
    cap = fig.text(0.06, 0.13, "", color=TXT, fontsize=14, fontweight="bold")

    quadros = []
    for kind, nf, arg in timeline():
        for j in range(nf):
            quadros.append((kind, j / (nf - 1), arg))

    def atualiza(i):
        kind, p, arg = quadros[i]
        ax.cla()
        tx.cla()
        tx.axis("off")
        estilo(ax, q)
        cena(ax, tx, cap, q, kind, p, arg, yl)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)

    anim = FuncAnimation(fig, atualiza, frames=len(quadros), interval=1000 / FPS)
    writer = FFMpegWriter(fps=FPS, bitrate=3000)
    anim.save(caminho, writer=writer, dpi=100, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    print(f"Gerado: {caminho}  ({len(quadros) / FPS:.0f} s)")


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    if args[0] == "todas":
        nums = sorted(QUESTOES)
    else:
        nums = [int(x) for x in args]
    os.makedirs("videos", exist_ok=True)
    for n in nums:
        if n not in QUESTOES:
            print(f"Questão {n} não está no conjunto (use 11 a 16).")
            continue
        gerar(n, os.path.join("videos", f"questao_{n}.mp4"))


if __name__ == "__main__":
    main()
