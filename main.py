import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==================================================
# FASE 1 - CARGA E ANÁLISE EXPLORATÓRIA (EDA)
# ==================================================

# Carregamento dos arquivos CSV
inversores = pd.read_csv("dados/inversores_5min_out2026.csv",
    sep=",",
    decimal=".",
    na_values=[" "]
)

meteorologica = pd.read_csv("dados/estacao_meteorologica_5min_out2026.csv",
    sep=",",
    decimal=".",
    na_values=[" "],
    skipfooter=1,
    engine="python"
)

usina = pd.read_csv("dados/usina_diario_out2026.csv",
    sep=",",
    decimal=".",
    na_values=[" "]
)

# Verificação das dimensões das tabelas
print("\n--- DIMENSÕES DAS TABELAS ---")

print("Inversores:", inversores.shape)
print("Meteorológica:", meteorologica.shape)
print("Usina:", usina.shape)


# Verificação dos primeiros e últimos registros
print("\n--- INVERSORES ---")
print(inversores.head())
print(inversores.tail())

print("\n--- ESTAÇÃO METEOROLÓGICA ---")
print(meteorologica.head())
print(meteorologica.tail())

print("\n--- USINA ---")
print(usina.head())
print(usina.tail())


print("\n--- TIPOS DE DADOS: INVERSORES ---")
print(inversores.dtypes)

print("\n--- TIPOS DE DADOS: METEOROLÓGICA ---")
print(meteorologica.dtypes)

print("\n--- TIPOS DE DADOS: USINA ---")
print(usina.dtypes)


# Análise da quantidade e do percentual de valores nulos.
def analisar_nulos(df):
    resultado = pd.DataFrame({
        "Quantidade de nulos": df.isnull().sum(),
        "Percentual de nulos (%)": (df.isnull().mean() * 100).round(2)
    })

    return resultado


print("\n--- VALORES NULOS: INVERSORES ---")
print(analisar_nulos(inversores))

print("\n--- VALORES NULOS: METEOROLÓGICA ---")
print(analisar_nulos(meteorologica))

print("\n--- VALORES NULOS: USINA ---")
print(analisar_nulos(usina))

# Análise estatística descritiva das tabelas.
print("\n--- ESTATÍSTICAS DESCRITIVAS: INVERSORES ---")
print(inversores.describe().T.to_string())

print("\n--- ESTATÍSTICAS DESCRITIVAS: METEOROLÓGICA ---")
print(meteorologica.describe().T.to_string())

print("\n--- ESTATÍSTICAS DESCRITIVAS: USINA ---")
print(usina.describe().T.to_string())

# Identificação preliminar de valores fisicamente impossíveis.
print("\n--- POSSÍVEIS ERROS DE LEITURA ---")

print("Potência ativa com código de erro:",
    (inversores["TOTALACTIVEPOWER"] == 2147483647).sum()
)

print("Temperatura interna igual a 3276.7:",
    (inversores["INTERNALAIRTEMPERATURE"] == 3276.7).sum()
)

print("Temperatura ambiente igual a 3276.7:",
    (meteorologica["AMBIENTTEMPERATURE"] == 3276.7).sum()
)

print("Irradiância no plano acima de 1500 W/m²:",
    (meteorologica["SLOPETRANSIENTIRRADIATION"] > 1500).sum()
)

# GRÁFICO 1 - Distribuição da irradiância solar
plt.figure(figsize=(10, 5))

sns.histplot(
    data=meteorologica,
    x="SLOPETRANSIENTIRRADIATION",
    bins=50
)

plt.title("Distribuição da irradiância no plano dos módulos")
plt.xlabel("Irradiância (W/m²)")
plt.ylabel("Quantidade de leituras")

plt.tight_layout()
plt.show()
# Análise do gráfico 1:
# A distribuição da irradiância apresenta assimetria à direita, com grande concentração de valores próximos de zero devido principalmente às leituras noturnas.

# GRÁFICO 2 - Irradiância e potência ao longo do dia
# Compara o dia de maior e menor irradiação do mês.
dia_maior = usina.loc[usina["DAILYIRRADIATION"].idxmax(), "DATA"]
dia_menor = usina.loc[usina["DAILYIRRADIATION"].idxmin(), "DATA"]

print("\n--- DIAS SELECIONADOS ---")
print("Dia com maior irradiação:", dia_maior)
print("Dia com menor irradiação:", dia_menor)

for dia in [dia_maior, dia_menor]:

    # Converte a data para o formato utilizado na telemetria.
    data = pd.to_datetime(dia, format="%d/%m/%Y")
    data = data.strftime("%Y-%m-%d")

    # Seleciona as leituras do dia.
    met_dia = meteorologica[
        meteorologica["DEVICETIME"].str.startswith(data)
    ].copy()

    inv_dia = inversores[
        inversores["DEVICETIME"].str.startswith(data)
    ].copy()

    # Desconsidera o código de erro apenas na visualização.
    inv_dia = inv_dia[
        inv_dia["TOTALACTIVEPOWER"] != 2147483647
    ]

    # Soma a potência dos inversores por horário e converte para kW.
    potencia = (
        inv_dia.groupby("DEVICETIME")["TOTALACTIVEPOWER"]
        .sum(min_count=1) / 1000
    )

    met_dia = met_dia.sort_values("DEVICETIME")

    fig, ax1 = plt.subplots(figsize=(12, 5))

    ax1.plot(
        pd.to_datetime(met_dia["DEVICETIME"]),
        met_dia["SLOPETRANSIENTIRRADIATION"],
        color="orange",
        label="Irradiância"
    )

    ax1.set_xlabel("Horário")
    ax1.set_ylabel("Irradiância (W/m²)", color="orange")

    # Análise do gráfico 2:
    # No dia 25/10/2026, identificado como o dia de maior irradiação do mês, foi observada uma queda de aproximadamente 50% na potência da usina entre 11h e 14h, mesmo com irradiância elevada.

    ax2 = ax1.twinx()

    ax2.plot(
        pd.to_datetime(potencia.index),
        potencia.values,
        color="blue",
        label="Potência"
    )

    ax2.set_ylabel("Potência da usina (kW)", color="blue")

    plt.title(f"Irradiância e potência - {dia}")

    fig.legend(loc="upper right", bbox_to_anchor=(0.88, 0.85))

    # Análise do gráfico 3:
    # No dia 06/10/2026, identificado como o dia de menor irradiação do mês, a geração apresentou diversas oscilações, possivelmente relacionadas às condições climáticas.
    # A potência acompanhou, de maneira geral, as variações da irradiância, diferentemente da queda observada em 25/10.

    plt.tight_layout()
    plt.show()

# GRÁFICO 4 - Distribuição da potência por inversor, o boxplot permite comparar a mediana, a dispersão e os valores extremos da potência dos inversores.
inv_grafico = inversores[
    inversores["TOTALACTIVEPOWER"] != 2147483647
].copy()

# Conversão da potência de W para kW.
inv_grafico["potencia_kw"] = (
    inv_grafico["TOTALACTIVEPOWER"] / 1000
)

plt.figure(figsize=(16, 6))

sns.boxplot(
    data=inv_grafico,
    x="PSKEY",
    y="potencia_kw",
    order=sorted(inv_grafico["PSKEY"].unique())
)

plt.title("Distribuição da potência por inversor")
plt.xlabel("Inversor")
plt.ylabel("Potência ativa (kW)")
plt.xticks(rotation=90)

plt.tight_layout()
plt.show()
# Análise do gráfico 4:
# A maioria dos inversores apresenta potência máxima próxima de 125 kW, coerente com sua capacidade nominal.
# Os inversores 2093517_1_10_3, 2093517_1_3_2, 2093517_1_6_3 e 2093517_1_9_3 apresentam medianas inferiores às dos demais.


# GRÁFICO 5 - Energia diária da usina
# Permite identificar os dias de maior e menor geração e observar a variação da produção ao longo do mês.
usina_grafico = usina.copy()

# Conversão temporária das datas para ordenar o gráfico.
usina_grafico["data_grafico"] = pd.to_datetime(
    usina_grafico["DATA"],
    format="%d/%m/%Y"
)

usina_grafico = usina_grafico.sort_values("data_grafico")

# Conversão da energia de Wh para kWh.
usina_grafico["energia_kwh"] = (
    usina_grafico["DAILYYIELDOFPLANT"] / 1000
)

plt.figure(figsize=(14, 6))

plt.bar(
    usina_grafico["DATA"],
    usina_grafico["energia_kwh"],
    color="steelblue"
)

# Linha de referência da energia média diária.
plt.axhline(
    usina_grafico["energia_kwh"].mean(),
    color="red",
    linestyle="--",
    label="Média diária"
)

plt.title("Energia diária da usina - Outubro de 2026")
plt.xlabel("Data")
plt.ylabel("Energia gerada (kWh)")
plt.xticks(rotation=90)
plt.legend()

plt.tight_layout()
plt.show()
# Análise do gráfico 5:
# A geração diária apresentou grande variação durante outubro, com média aproximada de 11379 kWh por dia.
# O dia 19/10 apresentou a maior geração, enquanto o dia 06/10 apresentou a menor.