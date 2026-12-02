import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
from scipy.optimize import linprog, milp, Bounds, LinearConstraint

# Configuração da página
st.set_page_config(
    page_title="SAD Salgados",
    page_icon="🥟",
    layout="wide"
)

st.title("🥟 SAD Salgados")
st.subheader("Sistema de Apoio à Decisão")

st.write(
    "Sistema para auxiliar na precificação, "
    "produção e gestão de salgados."
)

st.divider()

st.header("📊 Otimização da Produção - Método Simplex")

st.write(
    "Cadastre os produtos, informe seus custos e preços, "
    "e encontre a combinação que maximiza o lucro."
)

# Tabela inicial de produtos
dados_iniciais = pd.DataFrame({
    "Produto": ["Coxinha", "Risole", "Empada"],
    "Preco_venda": [2.50, 2.00, 3.00],
    "Custo_unitario": [1.70, 1.40, 2.00],
    "Massa_g": [50.0, 40.0, 60.0],
    "Recheio_g": [30.0, 20.0, 25.0],
    "Demanda_maxima": [None, None, None]
})

st.subheader("1. Cadastro dos produtos")

st.caption(
    "Você pode editar os produtos e adicionar novas linhas. "
    "A demanda máxima é opcional."
)

produtos = st.data_editor(
    dados_iniciais,
    num_rows="dynamic",
    width="stretch",
    hide_index=True,
    column_config={
        "Produto": st.column_config.TextColumn(
            "Nome do produto"
        ),
        "Preco_venda": st.column_config.NumberColumn(
            "Preço de venda (R$)",
            min_value=0.0,
            format="R$ %.2f"
        ),
        "Custo_unitario": st.column_config.NumberColumn(
            "Custo unitário (R$)",
            min_value=0.0,
            format="R$ %.2f"
        ),
        "Massa_g": st.column_config.NumberColumn(
            "Massa por unidade (g)",
            min_value=0.0
        ),
        "Recheio_g": st.column_config.NumberColumn(
            "Recheio por unidade (g)",
            min_value=0.0
        ),
        "Demanda_maxima": st.column_config.NumberColumn(
            "Demanda máxima (unidades)",
            min_value=0.0
        )
    }
)

st.divider()

st.subheader("2. Disponibilidade de ingredientes")

col1, col2 = st.columns(2)

with col1:
    massa_disponivel = st.number_input(
        "Massa disponível (gramas)",
        min_value=0.0,
        value=5000.0,
        step=100.0
    )

with col2:
    recheio_disponivel = st.number_input(
        "Recheio disponível (gramas)",
        min_value=0.0,
        value=2400.0,
        step=100.0
    )

st.divider()

st.subheader("3. Simulação de cenários")

st.write(
    "Altere a disponibilidade de ingredientes para "
    "simular diferentes condições de produção."
)

col1, col2 = st.columns(2)

with col1:
    massa_simulada = st.number_input(
        "Massa para simulação (gramas)",
        min_value=0.0,
        value=float(massa_disponivel),
        step=100.0,
        key="massa_simulada"
    )

with col2:
    recheio_simulado = st.number_input(
        "Recheio para simulação (gramas)",
        min_value=0.0,
        value=float(recheio_disponivel),
        step=100.0,
        key="recheio_simulado"
    )

st.divider()


# Executar otimização
if st.button("🚀 Otimizar produção", type="primary"):

    df = produtos.copy()

    # Limpar nomes
    df["Produto"] = (
        df["Produto"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df = df[df["Produto"] != ""].copy()

    colunas_numericas = [
        "Preco_venda",
        "Custo_unitario",
        "Massa_g",
        "Recheio_g"
    ]

    if df.empty:
        st.error("Cadastre pelo menos um produto.")

    else:
        # Converter dados para números
        for coluna in colunas_numericas + ["Demanda_maxima"]:
            df[coluna] = pd.to_numeric(
                df[coluna], errors="coerce"
            )

        # Validar campos obrigatórios
        if df[colunas_numericas].isnull().any().any():
            st.error("Existem campos obrigatórios vazios ou inválidos.")

        elif not np.isfinite(
            df[colunas_numericas].to_numpy(dtype=float)
        ).all():
            st.error("Existem valores numéricos inválidos.")

        elif np.isinf(
            df["Demanda_maxima"].dropna().to_numpy(dtype=float)
        ).any():
            st.error("A demanda máxima possui valor inválido.")

        elif (df[colunas_numericas] < 0).any().any():
            st.error("Os valores não podem ser negativos.")

        elif (df["Demanda_maxima"].dropna() < 0).any():
            st.error("A demanda máxima não pode ser negativa.")

        elif (
            (df["Massa_g"] == 0) &
            (df["Recheio_g"] == 0)
        ).any():
            st.error(
                "Cada produto deve consumir pelo menos "
                "um dos recursos disponíveis."
            )

        elif not np.isfinite(
            [massa_disponivel, recheio_disponivel]
        ).all() or min(
            massa_disponivel, recheio_disponivel
        ) < 0:
            st.error("A disponibilidade dos recursos é inválida.")

        else:
            # 1. Calcular lucro unitário
            df["Lucro_unitario"] = (
                df["Preco_venda"] -
                df["Custo_unitario"]
            )

            # 2. Definir função objetivo
            # O linprog minimiza: inverter o sinal para maximizar
            lucros = df["Lucro_unitario"].to_numpy(dtype=float)

            funcao_objetivo = -lucros

            # 3. Construir matriz de restrições
            matriz_restricoes = df[
                ["Massa_g", "Recheio_g"]
            ].to_numpy(dtype=float).T

            recursos = np.array([
                massa_disponivel,
                recheio_disponivel
            ], dtype=float)

            # 4. Definir limites de produção
            limites = []

            for demanda in df["Demanda_maxima"]:
                if pd.isna(demanda):
                    limites.append((0, None))
                else:
                    limites.append((0, float(demanda)))

            
            # 5. Resolver primeiro pelo Simplex Dual
            resultado_simplex = linprog(
                c=funcao_objetivo,
                A_ub=matriz_restricoes,
                b_ub=recursos,
                bounds=limites,
                method="highs-ds"
            )

            if resultado_simplex.success:

                # Resultado da Programação Linear contínua
                quantidades_continuas = resultado_simplex.x

                lucro_continuo = np.dot(
                    lucros,
                    quantidades_continuas
                )

                # 6. Preparar os limites das variáveis inteiras
                limites_inferiores = np.zeros(len(df))

                limites_superiores = np.array([
                    np.inf if limite[1] is None else limite[1]
                    for limite in limites
                ])

                # 7. Resolver pela Programação Linear Inteira
                restricoes = LinearConstraint(
                    matriz_restricoes,
                    lb=-np.inf,
                    ub=recursos
                )

                resultado_inteiro = milp(
                    c=funcao_objetivo,
                    integrality=np.ones(len(df)),
                    bounds=Bounds(
                        limites_inferiores,
                        limites_superiores
                    ),
                    constraints=restricoes
                )

                if resultado_inteiro.success:

                    quantidades = np.rint(resultado_inteiro.x)
                    st.write("Quantidades encontradas:", quantidades)

                    # 8. Validar a solução inteira
                    consumo = matriz_restricoes @ quantidades

                    tolerancia = 1e-7

                    solucao_valida = (
                        np.all(quantidades >= 0)
                        and np.allclose(
                            quantidades,
                            resultado_inteiro.x,
                            atol=tolerancia
                        )
                        and np.all(consumo <= recursos + tolerancia)
                        and np.all(quantidades <= limites_superiores)
                    )

                    if not solucao_valida:
                        st.error(
                            "A solução inteira não passou na validação."
                        )

                    else:
                        # 9. Calcular resultados
                        df["Quantidade_otima"] = quantidades

                        df["Lucro_total"] = (
                            df["Lucro_unitario"] *
                            df["Quantidade_otima"]
                        )

                        df["Faturamento"] = (
                            df["Preco_venda"] *
                            df["Quantidade_otima"]
                        )

                        df["Custo_total"] = (
                            df["Custo_unitario"] *
                            df["Quantidade_otima"]
                        )

                        lucro_maximo = df["Lucro_total"].sum()
                        faturamento = df["Faturamento"].sum()
                        custo_total = df["Custo_total"].sum()

                        st.success(
                            "Otimização inteira concluída e validada!"
                        )

                        # 10. Comparar os dois métodos
                        st.subheader("Comparação dos métodos")

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Simplex Dual (contínuo)",
                            f"R$ {lucro_continuo:.2f}"
                        )

                        col2.metric(
                            "Programação Linear Inteira",
                            f"R$ {lucro_maximo:.2f}"
                        )

                        # 11. Exibir plano de produção
                        st.subheader(
                            "Plano de produção recomendado"
                        )

                        tabela = df[
                            [
                                "Produto",
                                "Quantidade_otima",
                                "Lucro_unitario",
                                "Lucro_total"
                            ]
                        ].copy()

                        tabela.columns = [
                            "Produto",
                            "Quantidade recomendada",
                            "Lucro unitário (R$)",
                            "Lucro total (R$)"
                        ]

                        st.dataframe(
                            tabela,
                            width="stretch",
                            hide_index=True
                        )

                        # 12. Indicadores financeiros
                        st.subheader("Resultados financeiros")

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Lucro máximo",
                            f"R$ {lucro_maximo:.2f}"
                        )

                        col2.metric(
                            "Faturamento",
                            f"R$ {faturamento:.2f}"
                        )

                        col3.metric(
                            "Custos variáveis",
                            f"R$ {custo_total:.2f}"
                        )

                        # 13. # Análise do consumo e estoque restante
                        massa_utilizada = consumo[0]
                        recheio_utilizado = consumo[1]

                        massa_restante = massa_disponivel - massa_utilizada
                        recheio_restante = recheio_disponivel - recheio_utilizado

                        percentual_massa = (massa_utilizada / massa_disponivel * 100) if massa_disponivel > 0 else 0
                        percentual_recheio = (recheio_utilizado / recheio_disponivel * 100) if recheio_disponivel > 0 else 0

                        st.divider()
                        st.subheader("📦 Análise dos recursos disponíveis")

                        col1, col2 = st.columns(2)

                        with col1:
                            st.metric(
                            "Massa restante",
                            f"{massa_restante:.0f} g",
                            f"{percentual_massa:.1f}% utilizado"
                        )

                        with col2:
                            st.metric(
                            "Recheio restante",
                            f"{recheio_restante:.0f} g",
                            f"{percentual_recheio:.1f}% utilizado"
                        )

                        st.info(
                            "O sistema encontrou uma combinação de "
                            "produção com quantidades inteiras, respeitando "
                            "as restrições de recursos e demanda."
                        )
                        # 14. Simulação de um novo cenário
                        st.divider()
                        st.subheader("🔎 Resultado da simulação")

                        recursos_simulados = np.array([
                            massa_simulada,
                            recheio_simulado
                        ], dtype=float)

                        restricoes_simuladas = LinearConstraint(
                            matriz_restricoes,
                            lb=-np.inf,
                            ub=recursos_simulados
                        )

                        resultado_simulado = milp(
                            c=funcao_objetivo,
                            integrality=np.ones(len(df)),
                            bounds=Bounds(
                                limites_inferiores,
                                limites_superiores
                            ),
                            constraints=restricoes_simuladas
                        )

                        if resultado_simulado.success:

                            quantidades_simuladas = np.rint(
                                resultado_simulado.x
                            )

                            lucro_simulado = np.dot(
                                lucros,
                                quantidades_simuladas
                            )

                            diferenca_lucro = (
                                lucro_simulado - lucro_maximo
                            )

                            st.metric(
                                "Lucro máximo simulado",
                                f"R$ {lucro_simulado:.2f}",
                                f"R$ {diferenca_lucro:+.2f}"
                            )

                            tabela_simulada = pd.DataFrame({
                                "Produto": df["Produto"].values,
                                "Quantidade recomendada": quantidades_simuladas,
                                "Lucro total (R$)": (
                                    lucros * quantidades_simuladas
                                )
                            })

                            st.dataframe(
                                tabela_simulada,
                                width="stretch",
                                hide_index=True
                            )
                            # Consumo de ingredientes no cenário simulado
                            consumo_simulado = (
                                matriz_restricoes @ quantidades_simuladas
                            )

                            massa_utilizada_simulada = consumo_simulado[0]
                            recheio_utilizado_simulado = consumo_simulado[1]

                            massa_restante_simulada = (
                                massa_simulada - massa_utilizada_simulada
                            )

                            recheio_restante_simulado = (
                                recheio_simulado - recheio_utilizado_simulado
                            )

                            percentual_massa_simulada = (
                                massa_utilizada_simulada / massa_simulada * 100
                                if massa_simulada > 0 else 0
                            )

                            percentual_recheio_simulado = (
                                recheio_utilizado_simulado / recheio_simulado * 100
                                if recheio_simulado > 0 else 0
                            )

                            st.subheader("📦 Consumo de ingredientes - Simulação")

                            col1, col2 = st.columns(2)

                            with col1:
                                st.metric(
                                    "Massa restante",
                                    f"{massa_restante_simulada:.0f} g",
                                    f"{percentual_massa_simulada:.1f}% utilizado"
                                )

                            with col2:
                                st.metric(
                                    "Recheio restante",
                                    f"{recheio_restante_simulado:.0f} g",
                                    f"{percentual_recheio_simulado:.1f}% utilizado"
                                )
                            
                            # 15. Análise comparativa dos cenários
                            st.divider()
                            st.header("📊 Análise comparativa dos cenários")

                            # GRÁFICO 1 - Comparação dos lucros
                            st.subheader("1. Lucro original versus simulado")

                            dados_lucro = pd.DataFrame({
                                "Cenário": ["Original", "Simulado"],
                                "Lucro (R$)": [
                                    lucro_maximo,
                                    lucro_simulado
                                ]
                            })

                            fig_lucro = px.bar(
                                dados_lucro,
                                x="Cenário",
                                y="Lucro (R$)",
                                text_auto=".2f",
                                title="Comparação do lucro máximo",
                                labels={
                                    "Cenário": "Cenário",
                                    "Lucro (R$)": "Lucro (R$)"
                                }
                            )

                            st.plotly_chart(
                                fig_lucro,
                                width="stretch"
                            )

                            # GRÁFICO 2 - Comparação das quantidades
                            st.subheader("2. Quantidades produzidas")

                            dados_producao = pd.DataFrame({
                                "Produto": df["Produto"].values,
                                "Original": quantidades,
                                "Simulado": quantidades_simuladas
                            })

                            dados_producao = dados_producao.melt(
                                id_vars="Produto",
                                var_name="Cenário",
                                value_name="Quantidade"
                            )

                            fig_producao = px.bar(
                                dados_producao,
                                x="Produto",
                                y="Quantidade",
                                color="Cenário",
                                barmode="group",
                                text_auto=True,
                                title="Comparação da produção por produto"
                            )

                            st.plotly_chart(
                                fig_producao,
                                width="stretch"
                            )

                            # GRÁFICO 3 - Consumo dos ingredientes
                            st.subheader("3. Consumo dos ingredientes")

                            dados_consumo = pd.DataFrame([
                                {
                                    "Cenário": "Original",
                                    "Ingrediente": "Massa",
                                    "Situação": "Utilizado",
                                    "Quantidade (g)": massa_utilizada
                                },
                                {
                                    "Cenário": "Original",
                                    "Ingrediente": "Massa",
                                    "Situação": "Restante",
                                    "Quantidade (g)": massa_restante
                                },
                                {
                                    "Cenário": "Original",
                                    "Ingrediente": "Recheio",
                                    "Situação": "Utilizado",
                                    "Quantidade (g)": recheio_utilizado
                                },
                                {
                                    "Cenário": "Original",
                                    "Ingrediente": "Recheio",
                                    "Situação": "Restante",
                                    "Quantidade (g)": recheio_restante
                                },
                                {
                                    "Cenário": "Simulado",
                                    "Ingrediente": "Massa",
                                    "Situação": "Utilizado",
                                    "Quantidade (g)": massa_utilizada_simulada
                                },
                                {
                                    "Cenário": "Simulado",
                                    "Ingrediente": "Massa",
                                    "Situação": "Restante",
                                    "Quantidade (g)": massa_restante_simulada
                                },
                                {
                                    "Cenário": "Simulado",
                                    "Ingrediente": "Recheio",
                                    "Situação": "Utilizado",
                                    "Quantidade (g)": recheio_utilizado_simulado
                                },
                                {
                                    "Cenário": "Simulado",
                                    "Ingrediente": "Recheio",
                                    "Situação": "Restante",
                                    "Quantidade (g)": recheio_restante_simulado
                                }
                            ])

                            fig_consumo = px.bar(
                                dados_consumo,
                                x="Ingrediente",
                                y="Quantidade (g)",
                                color="Situação",
                                facet_col="Cenário",
                                barmode="stack",
                                text_auto=True,
                                title="Utilização e saldo dos ingredientes"
                            )

                            st.plotly_chart(
                                fig_consumo,
                                width="stretch"
                            )

                        else:
                            st.error(
                                "Falha na simulação: "
                                + resultado_simulado.message
                            )

                else:
                    st.error(
                        "Falha na otimização inteira: "
                        + resultado_inteiro.message
                    )

            else:
                st.error(
                    "Falha no Simplex Dual: "
                    + resultado_simplex.message
                )


            st.divider()

            st.caption("SAD Salgados - Projeto acadêmico")
