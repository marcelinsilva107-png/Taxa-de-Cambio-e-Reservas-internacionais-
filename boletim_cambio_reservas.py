"""
Boletim de conjuntura - Taxa de câmbio e Reservas internacionais (BACEN/SGS)

Pipeline:
  1. TABELA BASE (formato longo): periodo | indicador | valor
     (séries obtidas pelo pacote python-bcb, que usa a API do SGS)
  2. TABELA INTERMEDIÁRIA 1: acumulado no ano
  3. TABELA INTERMEDIÁRIA 2: acumulado em 12 meses (4 trimestres, se trimestral)
  4. TABELA INTERMEDIÁRIA 3: Tabela 1 vs. mesmo período do ano anterior
  5. TABELA INTERMEDIÁRIA 4: Tabela 2 vs. mesmo período do ano anterior
  6. TABELA FINAL (formato largo): últimas 3 observações da base +
     colunas das tabelas intermediárias para o último período

Tipos de variável (campo "tipo" do catálogo INDICADORES):
  - "estoque": posição/nível em um ponto do tempo (câmbio, reservas).
        Acumulado no ano     = valor / valor do último período do ano anterior - 1   (%)
        Acumulado em 12 meses = valor / valor de 12 meses antes - 1                  (%)
  - "fluxo": quantidade gerada ao longo do período (ex.: saldo comercial).
        Acumulado no ano     = soma de janeiro até o período
        Acumulado em 12 meses = soma dos últimos 12 meses
  - "taxa": variação % por período (ex.: IPCA mensal). Capitalização composta.
        Acumulado no ano     = prod(1 + r) - 1, de janeiro até o período
        Acumulado em 12 meses = prod(1 + r) - 1, nos últimos 12 períodos

Frequência (campo "freq"): "M" = mensal (12 períodos/ano), "T" = trimestral (4 períodos/ano).

Uso:
    python boletim_cambio_reservas.py
    python boletim_cambio_reservas.py --inicio 01/01/2010 --ref 2026-11
    python boletim_cambio_reservas.py --demo        # dados sintéticos, sem internet

Dependências:  pip install -r requirements.txt
"""

import argparse
import sys
import time
from datetime import date, datetime

import numpy as np
import pandas as pd

PERIODOS_POR_ANO = {"M": 12, "T": 4}
JANELA_ANOS = 9  # a API limita consultas de séries diárias a 10 anos

# ----------------------------------------------------------------------------
# CATÁLOGO DE INDICADORES
#   codigo    : código da série no SGS (séries diárias; ver sgspub / dadosabertos.bcb.gov.br)
#   agregacao : como transformar a série diária em mensal/trimestral: ultimo | media | soma
#   tipo      : estoque | fluxo | taxa
#   freq      : M | T  (frequência da tabela base)
# Para incluir outro indicador, basta acrescentar uma linha aqui.
# ----------------------------------------------------------------------------
INDICADORES = {
    "Câmbio R$/US$ (venda) - fim de período": dict(
        codigo=1, agregacao="ultimo", tipo="estoque", freq="M", unidade="R$/US$"),
    "Câmbio R$/US$ (venda) - média do mês": dict(
        codigo=1, agregacao="media", tipo="estoque", freq="M", unidade="R$/US$"),
    "Reservas internacionais (conceito liquidez)": dict(
        codigo=13982, agregacao="ultimo", tipo="estoque", freq="M", unidade="US$ milhões"),
}


# ============================================================================
# 1) OBTENÇÃO DOS DADOS (python-bcb)
# ============================================================================
def obter_serie_diaria(codigo: int, inicio: date, fim: date, tentativas: int = 3) -> pd.Series:
    """Baixa uma série do SGS via python-bcb, dividindo em janelas < 10 anos."""
    from bcb import sgs

    partes = []
    ini = pd.Timestamp(inicio)
    limite = pd.Timestamp(fim)
    while ini <= limite:
        fi = min(ini + pd.DateOffset(years=JANELA_ANOS) - pd.Timedelta(days=1), limite)
        for t in range(1, tentativas + 1):
            try:
                df = sgs.get({"valor": codigo}, start=ini.date(), end=fi.date())
                break
            except Exception as erro:  # rede, API fora do ar, janela sem dados...
                if t == tentativas:
                    raise RuntimeError(f"Falha ao obter a série SGS {codigo}: {erro}") from erro
                time.sleep(2 * t)
        if df is not None and len(df):
            partes.append(df.iloc[:, 0])
        ini = fi + pd.Timedelta(days=1)

    if not partes:
        raise RuntimeError(f"Série SGS {codigo} sem dados entre {inicio} e {fim}.")
    s = pd.concat(partes)
    s = pd.to_numeric(s, errors="coerce")
    s.index = pd.to_datetime(s.index)
    return s[~s.index.duplicated()].sort_index().dropna()


def obter_serie_sintetica(codigo: int, inicio: date, fim: date) -> pd.Series:
    """Série diária fictícia (só para testar o pipeline sem internet)."""
    rng = np.random.default_rng(codigo)
    idx = pd.bdate_range(inicio, fim)
    base = 5.0 if codigo == 1 else 350_000.0
    passo = 0.004 if codigo == 1 else 0.002
    return pd.Series(base * np.exp(np.cumsum(rng.normal(0, passo, len(idx)))), index=idx)


# ============================================================================
# 2) TABELA BASE (formato longo)
# ============================================================================
def agregar(serie: pd.Series, agregacao: str, freq: str, hoje: date, incluir_parcial: bool) -> pd.Series:
    """Diária -> mensal/trimestral. Índice = primeiro dia do período."""
    pr = serie.index.to_period("M" if freq == "M" else "Q")
    g = serie.groupby(pr)
    out = {"ultimo": g.last, "media": g.mean, "soma": g.sum}[agregacao]()
    if not incluir_parcial and len(out) and out.index[-1] == pd.Period(hoje, "M" if freq == "M" else "Q"):
        out = out.iloc[:-1]  # período corrente ainda não fechou
    out.index = out.index.to_timestamp()
    return out


def montar_tabela_base(inicio: date, fim: date, demo: bool = False, incluir_parcial: bool = False) -> pd.DataFrame:
    """Retorna a tabela base longa: periodo | indicador | valor."""
    buscar = obter_serie_sintetica if demo else obter_serie_diaria
    cache, partes = {}, []
    for nome, cfg in INDICADORES.items():
        cod = cfg["codigo"]
        if cod not in cache:
            print(f"→ Baixando SGS {cod}" + (" (sintético)" if demo else ""))
            cache[cod] = buscar(cod, inicio, fim)
        s = agregar(cache[cod], cfg["agregacao"], cfg["freq"], date.today(), incluir_parcial)
        partes.append(pd.DataFrame({"periodo": s.index, "indicador": nome, "valor": s.values}))
    return pd.concat(partes, ignore_index=True)


# ============================================================================
# 3) FUNÇÕES DE ACUMULADO
# ============================================================================
def _subperiodo(idx: pd.DatetimeIndex, freq: str):
    return idx.month if freq == "M" else (idx.month - 1) // 3 + 1


def _grade_completa(g: pd.DataFrame, freq: str) -> pd.Series:
    """Série de um indicador numa grade sem buracos (faltantes = NaN),
    para que defasagens de 12 meses / 4 trimestres sejam sempre corretas."""
    idx = pd.date_range(g["periodo"].min(), g["periodo"].max(), freq="MS" if freq == "M" else "QS")
    return g.set_index("periodo")["valor"].astype(float).reindex(idx)


def _acum_ano(s: pd.Series, tipo: str, freq: str) -> pd.Series:
    n = PERIODOS_POR_ANO[freq]
    ano = s.index.year
    if tipo == "fluxo":
        return s.groupby(ano).transform(lambda x: x.cumsum(skipna=False))
    if tipo == "taxa":
        f = 1 + s / 100
        return (f.groupby(ano).transform(lambda x: x.cumprod(skipna=False)) - 1) * 100
    if tipo == "estoque":
        sub = pd.Series(_subperiodo(s.index, freq), index=s.index)
        fim_ano = s[sub == n]  # último período de cada ano
        mapa = pd.Series(fim_ano.values, index=fim_ano.index.year)
        ref = pd.Series(ano - 1, index=s.index).map(mapa)
        return (s / ref - 1) * 100
    raise ValueError(f"tipo desconhecido: {tipo}")


def _acum_12m(s: pd.Series, tipo: str, freq: str) -> pd.Series:
    n = PERIODOS_POR_ANO[freq]
    if tipo == "fluxo":
        return s.rolling(n, min_periods=n).sum()
    if tipo == "taxa":
        f = 1 + s / 100
        return (f.rolling(n, min_periods=n).apply(np.prod, raw=True) - 1) * 100
    if tipo == "estoque":
        return (s / s.shift(n) - 1) * 100
    raise ValueError(f"tipo desconhecido: {tipo}")


def _aplicar(base: pd.DataFrame, funcao) -> pd.DataFrame:
    partes = []
    for nome, g in base.groupby("indicador", sort=False):
        cfg = INDICADORES[nome]
        r = funcao(_grade_completa(g, cfg["freq"]), cfg["tipo"], cfg["freq"]).dropna()
        partes.append(pd.DataFrame({"periodo": r.index, "indicador": nome, "valor": r.values}))
    return pd.concat(partes, ignore_index=True)


def acumulado_no_ano(base: pd.DataFrame) -> pd.DataFrame:
    """TABELA INTERMEDIÁRIA 1."""
    return _aplicar(base, _acum_ano)


def acumulado_12_meses(base: pd.DataFrame) -> pd.DataFrame:
    """TABELA INTERMEDIÁRIA 2."""
    return _aplicar(base, _acum_12m)


def comparar_com_ano_anterior(tab: pd.DataFrame) -> pd.DataFrame:
    """TABELAS INTERMEDIÁRIAS 3 e 4: junta a tabela a ela mesma
    (chaves: indicador e periodo_anterior = periodo com ano-1) e calcula
    valor / valor_ano_anterior - 1."""
    t = tab.copy()
    t["periodo_anterior"] = t["periodo"] - pd.DateOffset(years=1)
    ref = tab.rename(columns={"periodo": "periodo_anterior", "valor": "valor_ano_anterior"})
    m = t.merge(ref, on=["indicador", "periodo_anterior"], how="left")
    # a razão só é interpretável com base positiva; use dif_abs nos demais casos
    m["var_relativa_pct"] = np.where(
        m["valor_ano_anterior"] > 0, (m["valor"] / m["valor_ano_anterior"] - 1) * 100, np.nan)
    m["dif_abs"] = m["valor"] - m["valor_ano_anterior"]
    return m


# ============================================================================
# 4) TABELA FINAL (largo)
# ============================================================================
def periodo_referencia(base: pd.DataFrame, ref: str | None) -> pd.Timestamp:
    if ref:
        return pd.Timestamp(ref + "-01") if len(ref) == 7 else pd.Timestamp(ref)
    # último período disponível para TODOS os indicadores
    return base.groupby("indicador")["periodo"].max().min()


def tabela_final(base, t1, t2, t3, t4, ref: pd.Timestamp, n_ultimas: int = 3) -> pd.DataFrame:
    ordem = list(INDICADORES)
    periodos = sorted(p for p in base["periodo"].unique() if p <= ref)[-n_ultimas:]
    larga = base[base["periodo"].isin(periodos)].pivot(index="indicador", columns="periodo", values="valor")
    larga.columns = [pd.Timestamp(c).strftime("%Y-%m") for c in larga.columns]
    r = ref.strftime("%Y-%m")

    def pega(tab, col="valor"):
        return tab[tab["periodo"] == ref].set_index("indicador")[col]

    larga[f"Ac. no ano (até {r}) %"] = pega(t1)
    larga[f"Ac. 12 meses (até {r}) %"] = pega(t2)
    larga[f"Ac. no ano vs ano anterior (até {r}) %"] = pega(t3, "var_relativa_pct")
    larga[f"Ac. 12 meses vs 12 meses anteriores (até {r}) %"] = pega(t4, "var_relativa_pct")
    return larga.reindex(ordem).rename_axis("indicador").reset_index()


# ============================================================================
# 5) SAÍDA
# ============================================================================
def _datas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ("periodo", "periodo_anterior"):
        if c in df:
            df[c] = df[c].dt.date
    return df


def salvar(saida: str, tabs: dict, demo: bool):
    import os
    pasta = os.path.dirname(saida)
    if pasta:
        os.makedirs(pasta, exist_ok=True)

    meta = pd.DataFrame(
        [(n, c["codigo"], c["agregacao"], c["tipo"], c["freq"], c["unidade"]) for n, c in INDICADORES.items()],
        columns=["indicador", "codigo_sgs", "agregacao", "tipo", "freq", "unidade"])
    if demo:
        meta["aviso"] = "DADOS SINTÉTICOS - apenas teste"

    with pd.ExcelWriter(f"{saida}.xlsx") as xl:
        for nome, df in tabs.items():
            _datas(df).to_excel(xl, sheet_name=nome[:31], index=False)
        meta.to_excel(xl, sheet_name="metadados", index=False)

    tabs["tabela_final"].to_csv(f"{saida}_tabela_final.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
    _datas(tabs["base_longa"]).to_csv(f"{saida}_base_longa.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
    print(f"✔ Salvo: {saida}.xlsx, {saida}_tabela_final.csv, {saida}_base_longa.csv")


def main():
    p = argparse.ArgumentParser(description="Boletim: câmbio e reservas internacionais (BACEN/SGS)")
    p.add_argument("--inicio", default="01/01/2008", help="Data inicial (dd/mm/aaaa)")
    p.add_argument("--fim", default=date.today().strftime("%d/%m/%Y"), help="Data final (dd/mm/aaaa)")
    p.add_argument("--ref", help="Período de referência da tabela final (AAAA-MM). Padrão: último comum a todos")
    p.add_argument("--saida", default="dados/boletim_cambio_reservas", help="Prefixo dos arquivos de saída")
    p.add_argument("--incluir-periodo-corrente", action="store_true", help="Inclui o mês/trimestre ainda não fechado")
    p.add_argument("--demo", action="store_true", help="Usa dados sintéticos (sem internet)")
    a = p.parse_args()

    inicio = datetime.strptime(a.inicio, "%d/%m/%Y").date()
    fim = datetime.strptime(a.fim, "%d/%m/%Y").date()
    if inicio > fim:
        sys.exit("Erro: a data inicial é posterior à data final.")

    base = montar_tabela_base(inicio, fim, a.demo, a.incluir_periodo_corrente)
    t1 = acumulado_no_ano(base)
    t2 = acumulado_12_meses(base)
    t3 = comparar_com_ano_anterior(t1)
    t4 = comparar_com_ano_anterior(t2)
    ref = periodo_referencia(base, a.ref)
    final = tabela_final(base, t1, t2, t3, t4, ref)

    salvar(a.saida, {
        "tabela_final": final, "base_longa": base,
        "interm1_ac_ano": t1, "interm2_ac_12m": t2,
        "interm3_var_ac_ano": t3, "interm4_var_12m": t4,
    }, a.demo)

    print(f"\nPeríodo de referência: {ref:%Y-%m}\n")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:,.2f}".format):
        print(final.to_string(index=False))


if __name__ == "__main__":
    main()
