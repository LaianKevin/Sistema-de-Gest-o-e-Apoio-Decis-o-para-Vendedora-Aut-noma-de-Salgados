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

with st.expander("📖 Como utilizar o SAD Salgados"):
    st.markdown("""
    ### Bem-vindo ao SAD Salgados!

    O sistema auxilia no cálculo dos custos de produção, no planejamento
    e na otimização da produção de salgados, buscando a combinação
    de produtos que proporcione maior lucratividade.

    **Siga estas etapas para utilizar o sistema:**

    **1. Cadastro dos produtos**
    - Confira os produtos cadastrados.
    - Edite preços de venda, tipos de preparo e quantidades utilizadas.
    - Informe a demanda máxima quando desejar limitar a produção.
    - Clique no cadastro para expandir ou ocultar a tabela.

    **2. Custos e ingredientes**
    - Confira os preços dos ingredientes.
    - Atualize os valores conforme suas compras.
    - Altere as receitas e os rendimentos quando necessário.
    - Utilize as tabelas expansíveis para consultar ou editar os dados.

    **3. Custos de produção**
    - Confira os custos de massa, recheio, óleo e empanamento.
    - Informe os custos e estoques dos recheios preparados.
    - Consulte o custo total estimado de cada produto.

    **4. Disponibilidade de recursos**
    - Informe a quantidade de massa disponível em gramas.
    - Informe a quantidade de recheio disponível em gramas.
    - Esses valores serão utilizados como limites para a otimização.

    **5. Otimização da produção**
    - Escolha o cenário de venda:
        - **Consumo:** considera os preços de venda direta ao consumidor.
        - **Revenda:** considera os preços praticados para quem compra os salgados para revender.
    - Clique em "Otimizar produção".
    - Aguarde o processamento dos métodos de otimização.

    **6. Interpretação dos resultados**
    - Consulte o plano de produção recomendado, com quantidades inteiras.
    - Compare os resultados do Simplex Dual e da Programação Linear Inteira.
    - Analise o lucro estimado, o faturamento e os custos de produção.
    - Confira o consumo e os recursos restantes.

    **7. Simulação de cenários**
    - Abra a seção "Simular outro cenário".
    - Informe outras quantidades de massa e recheio.
    - Execute a otimização para avaliar as novas condições.
    - Compare os resultados simulados com o cenário original.

    **Observação:** os valores iniciais podem conter estimativas.
    Confira e atualize os dados antes de utilizar os resultados
    como referência para decisões reais.

    Os resultados representam estimativas matemáticas e dependem
    da qualidade dos dados cadastrados e das restrições informadas.
    """)

st.divider()

st.header("📋 Dados para o planejamento da produção")

st.info(
    "Comece conferindo o cadastro dos produtos, os preços dos "
    "ingredientes e as receitas. Depois, informe os recursos "
    "disponíveis e execute a otimização para obter uma sugestão "
    "de produção mais lucrativa."
)


# Cadastro inicial dos produtos

dados_iniciais = pd.DataFrame([
    # Salgados normais
    ["Coxinha de frango", "Normal", "Frango", "Frito", 2.00, 1.60, 40, 15, None],
    ["Coxinha de carne", "Normal", "Carne", "Frito", 2.00, 1.60, 40, 15, None],
    ["Empada de frango", "Normal", "Frango", "Forno", 3.00, 2.35, 40, 20, None],
    ["Pastel de frango", "Normal", "Frango", "Frito", 2.00, 1.30, 15, 15, None],
    ["Pastel de carne", "Normal", "Carne", "Frito", 2.00, 1.30, 15, 15, None],
    ["Pastel de queijo", "Normal", "Queijo", "Frito", 2.00, 1.30, 15, 15, None],
    ["Enroladinho de frango", "Normal", "Frango", "Forno", 3.00, 2.35, 50, 30, None],
    ["Enroladinho de carne", "Normal", "Carne", "Forno", 3.00, 2.35, 50, 30, None],
    ["Enroladinho de presunto e queijo", "Normal", "Presunto e queijo", "Forno", 3.00, 2.35, 50, 30, None],
    ["Enroladinho de salsicha frito", "Normal", "Salsicha", "Frito", 2.00, 1.60, 60, 40, None],
    ["Enroladinho de salsicha de forno", "Normal", "Salsicha", "Forno", 3.00, 2.35, 60, 40, None],

    # Mini salgados
    ["Mini coxinha de frango", "Mini", "Frango", "Frito", 0.60, 0.60, 10, 5, None],
    ["Mini coxinha de carne", "Mini", "Carne", "Frito", 0.60, 0.60, 10, 5, None],
    ["Mini empada de frango", "Mini", "Frango", "Forno", 0.60, 0.60, 8, 4, None],
    ["Mini pastel de frango", "Mini", "Frango", "Frito", 0.60, 0.60, 6, 4, None],
    ["Mini pastel de carne", "Mini", "Carne", "Frito", 0.60, 0.60, 6, 4, None],
    ["Mini enroladinho de frango", "Mini", "Frango", "Forno", 0.60, 0.60, 10, 5, None],
    ["Mini enroladinho de presunto e queijo", "Mini", "Presunto e queijo", "Forno", 0.60, 0.60, 10, 5, None],
], columns=[
    "Produto",
    "Categoria",
    "Recheio",
    "Preparo",
    "Preco_consumo",
    "Preco_revenda",
    "Massa_g",
    "Recheio_g",
    "Demanda_maxima"
])

with st.expander("🍽️ Cadastro dos produtos", expanded=False):

    st.caption(
        "Cadastre e edite as variedades de salgados. "
        "Os preços dos minis são por unidade. "
        "A demanda máxima pode ser informada posteriormente."
    )

    produtos = st.data_editor(
        dados_iniciais,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        column_config={
            "Produto": st.column_config.TextColumn("Nome do produto"),
            "Categoria": st.column_config.SelectboxColumn(
                "Categoria",
                options=["Normal", "Mini"]
            ),
            "Recheio": st.column_config.TextColumn("Recheio"),
            "Preparo": st.column_config.SelectboxColumn(
                "Preparo",
                options=["Frito", "Forno"]
            ),
            "Preco_consumo": st.column_config.NumberColumn(
                "Preço consumo (R$)",
                min_value=0.0,
                format="R$ %.2f"
            ),
            "Preco_revenda": st.column_config.NumberColumn(
                "Preço revenda (R$)",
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


# Cadastro de custos dos ingredientes
st.divider()

with st.expander("🧾 Cadastro de custos e ingredientes", expanded=False):

    st.caption(
        "Os preços iniciais são referências baseadas nos valores "
        "informados. Altere o preço adotado conforme suas compras."
    )

    dados_ingredientes = pd.DataFrame({
        "Categoria": [
            "Recheio", "Recheio", "Recheio", "Recheio", "Recheio",
            "Massa", "Massa", "Massa", "Massa", "Massa",
            "Massa", "Massa", "Massa",
            "Fritura"
        ],
        "Ingrediente": [
            "Carne bovina",
            "Frango",
            "Queijo de manteiga",
            "Presunto",
            "Salsicha",
            "Margarina",
            "Farinha de trigo",
            "Fermento biológico",
            "Ovo",
            "Açúcar",
            "Sal",
            "Leite",
            "Farinha de rosca",
            "Óleo de soja"
        ],
        "Unidade": [
            "R$/kg", "R$/kg", "R$/kg", "R$/kg", "R$/kg",
            "R$/kg", "R$/kg", "R$/kg", "R$/un", "R$/kg",
            "R$/kg", "R$/L", "R$/kg", "R$/L"
        ],
        "Preco_minimo": [
            36.00, 11.99, 29.90, 25.80, 11.00,
            7.67, 3.29, 71.92, 0.50, 2.99,
            2.69, 4.79, 12.00, 9.99
        ],
        "Preco_maximo": [
            56.00, 28.00, 53.00, 49.90, 18.00,
            14.93, 5.99, 92.72, 0.80, 4.50,
            3.99, 5.99, 12.00, 11.67
        ],
        "Preco_adotado": [
            46.00, 20.00, 41.45, 37.85, 14.50,
            11.30, 4.64, 82.32, 0.65, 3.75,
            3.34, 5.39, 12.00, 10.83
        ],
        "Origem": [
            "Estimativa", "Estimativa", "Estimativa",
            "Estimativa", "Estimativa", "Estimativa",
            "Estimativa", "Estimativa", "Estimativa",
            "Estimativa", "Estimativa", "Estimativa",
            "Informado", "Estimativa"
        ]
    })

    ingredientes = st.data_editor(
        dados_ingredientes,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        key="tabela_ingredientes",
        column_config={
            "Categoria": st.column_config.TextColumn("Categoria"),
            "Ingrediente": st.column_config.TextColumn("Ingrediente"),
            "Unidade": st.column_config.TextColumn("Unidade"),
            "Preco_minimo": st.column_config.NumberColumn(
                "Preço mínimo", min_value=0.0, format="R$ %.2f"
            ),
            "Preco_maximo": st.column_config.NumberColumn(
                "Preço máximo", min_value=0.0, format="R$ %.2f"
            ),
            "Preco_adotado": st.column_config.NumberColumn(
                "Preço adotado", min_value=0.0, format="R$ %.2f"
            ),
            "Origem": st.column_config.TextColumn("Origem do valor")
        }
    )

    st.caption(
        "Os preços adotados são valores iniciais editáveis. "
        "Eles ainda não são utilizados nos cálculos de lucro."
    )



# Cadastro das receitas de massa

st.divider()


with st.expander("🥣 Receitas das massas", expanded=False):

    st.write(
        "Informe os ingredientes utilizados em cada preparação. "
        "As quantidades podem ser alteradas conforme a receita real."
    )

    dados_receitas = pd.DataFrame({
        "Receita": [
            "Fritura",
            "Fritura",
            "Forno",
            "Forno",
            "Forno",
            "Forno",
            "Forno",
            "Forno",
            "Forno",
            "Empada",
            "Empada",
            "Empada"
        ],
        "Ingrediente": [
            "Farinha de trigo",
            "Margarina",
            "Margarina",
            "Farinha de trigo",
            "Ovo",
            "Açúcar",
            "Sal",
            "Leite",
            "Fermento biológico",
            "Margarina",
            "Farinha de trigo",
            "Ovo"
        ],
        "Quantidade": [
            2200.0,
            100.0,
            100.0,
            1200.0,
            2.0,
            100.0,
            50.0,
            500.0,
            50.0,
            800.0,
            1200.0,
            2.0
        ],
        "Unidade": [
            "g", "g", "g", "g", "un", "g", "g", "ml", "g",
            "g", "g", "un"
        ]
    })

    receitas = st.data_editor(
        dados_receitas,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        key="tabela_receitas",
        column_config={
            "Receita": st.column_config.SelectboxColumn(
                "Tipo de massa",
                options=["Fritura", "Forno"]
            ),
            "Ingrediente": st.column_config.SelectboxColumn(
                "Ingrediente",
                options=ingredientes["Ingrediente"].tolist()
            ),
            "Quantidade": st.column_config.NumberColumn(
                "Quantidade",
                min_value=0.0
            ),
            "Unidade": st.column_config.SelectboxColumn(
                "Unidade",
                options=["g", "ml", "un"]
            )
        }
    )


col1, col2 = st.columns(2)

with col1:
    rendimento_fritura = st.number_input(
        "Rendimento estimado da massa de fritura (unidades)",
        min_value=1,
        value=70,
        step=1
    )

with col2:
    rendimento_forno = st.number_input(
        "Rendimento estimado da massa de forno (unidades)",
        min_value=1,
        value=80,
        step=1
    )

with col1:
    rendimento_empada_normal = st.number_input(
        "Rendimento da massa de empada normal (unidades)",
        min_value=1,
        value=40,
        step=1
    )

with col2:
    rendimento_empada_mini = st.number_input(
        "Rendimento da massa de mini empada (unidades)",
        min_value=1,
        value=200,
        step=1
    )

# Cálculo do custo das receitas

precos_ingredientes = ingredientes.set_index(
    "Ingrediente"
)["Preco_adotado"].to_dict()

custos_receitas = []

for tipo in ["Fritura", "Forno", "Empada"]:
    receita_atual = receitas[receitas["Receita"] == tipo]
    custo_total = 0.0

    for _, item in receita_atual.iterrows():
        ingrediente = item["Ingrediente"]
        quantidade = item["Quantidade"]
        unidade = item["Unidade"]

        preco = precos_ingredientes.get(ingrediente)

        if pd.isna(quantidade) or preco is None or pd.isna(preco):
            continue

        if unidade in ["g", "ml"]:
            custo_item = (quantidade / 1000) * preco
        else:
            custo_item = quantidade * preco

        custo_total += custo_item

    if tipo == "Fritura":
        rendimentos = {
            "Fritura": rendimento_fritura
        }
    elif tipo == "Forno":
        rendimentos = {
            "Forno": rendimento_forno
        }
    else:
        rendimentos = {
            "Empada normal": rendimento_empada_normal,
            "Mini empada": rendimento_empada_mini
        }

    for nome, rendimento in rendimentos.items():
        custos_receitas.append({
            "Receita": nome,
            "Custo do lote (R$)": custo_total,
            "Rendimento estimado": rendimento,
            "Custo médio por unidade (R$)": custo_total / rendimento
        })


st.subheader("Estoque de massas de pastel")

col1, col2 = st.columns(2)

with col1:
    preco_pacote_pastel = st.number_input(
        "Preço do pacote de 50 massas (R$)",
        min_value=0.0,
        value=17.00,
        step=0.50,
        key="preco_pacote_pastel"
    )

with col2:
    quantidade_pacote_pastel = st.number_input(
        "Quantidade de massas por pacote",
        min_value=1,
        value=50,
        step=1,
        key="quantidade_pacote_pastel"
    )

custo_massa_pastel = (
    preco_pacote_pastel / quantidade_pacote_pastel
)

estoque_massa_pastel = st.number_input(
    "Quantidade de massas de pastel disponíveis",
    min_value=0,
    max_value=1500,
    value=0,
    step=50,
    key="estoque_massa_pastel"
)

st.metric(
    "Custo por massa de pastel",
    f"R$ {custo_massa_pastel:.2f}"
)

st.metric(
    "Valor do estoque disponível",
    f"R$ {estoque_massa_pastel * custo_massa_pastel:.2f}"
)

st.caption(
    "O estoque máximo habitual informado é de 1.500 massas. "
    "O custo unitário é calculado automaticamente pelo preço do pacote."
)


resultado_receitas = pd.DataFrame(custos_receitas)

st.markdown("#### Resultado do custo das massas")

st.dataframe(
    resultado_receitas,
    width="stretch",
    hide_index=True,
    column_config={
        "Custo do lote (R$)": st.column_config.NumberColumn(
            format="R$ %.2f"
        ),
        "Custo médio por unidade (R$)": st.column_config.NumberColumn(
            format="R$ %.4f"
        )
    }
)

st.caption(
    "O custo médio por unidade é uma estimativa baseada no "
    "rendimento informado. O custo real de massa de cada salgado "
    "será refinado posteriormente conforme seu peso."
)

st.info(
    "O caldo de frango não foi incluído como ingrediente comprado, "
    "pois é aproveitado do cozimento do frango utilizado no recheio. "
    "Assim, evitamos contabilizar esse custo duas vezes."
)


st.subheader("Custos de fritura e empanamento")

dados_custos_preparo = pd.DataFrame([
    {
        "Processo": "Fritura",
        "Item": "Óleo de soja",
        "Quantidade": 4.0,
        "Unidade": "L",
        "Preco_embalagem": 10.83,
        "Volume_embalagem": 0.9,
        "Consumo_por_unidade": 300,
        "Observacao": "4 litros para aproximadamente 300 salgados fritos"
    },
    {
        "Processo": "Empanamento",
        "Item": "Farinha de rosca",
        "Quantidade": 1.0,
        "Unidade": "kg",
        "Preco_embalagem": 12.00,
        "Volume_embalagem": 1.0,
        "Consumo_por_unidade": 15,
        "Observacao": "Estimativa de 15 g por salgado empanado"
    }
])

custos_preparo = st.data_editor(
    dados_custos_preparo,
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    key="tabela_custos_preparo",
    column_config={
        "Processo": st.column_config.SelectboxColumn(
            "Processo",
            options=["Fritura", "Empanamento"]
        ),
        "Quantidade": st.column_config.NumberColumn(
            "Quantidade",
            min_value=0.0
        ),
        "Preco_embalagem": st.column_config.NumberColumn(
            "Preço da embalagem (R$)",
            min_value=0.0,
            format="R$ %.2f"
        ),
        "Volume_embalagem": st.column_config.NumberColumn(
            "Volume da embalagem",
            min_value=0.001
        ),
        "Consumo_por_unidade": st.column_config.NumberColumn(
            "Consumo por unidade",
            min_value=0.0
        )
    }
)

st.caption(
    "Os valores de consumo são estimativas iniciais e podem ser editados."
)

# Cálculo dos custos por salgado
custos_unitarios_preparo = {}

for _, item in custos_preparo.iterrows():
    if item["Volume_embalagem"] <= 0:
        continue

    if item["Processo"] == "Fritura":
        custo_total = (
            item["Quantidade"] * item["Preco_embalagem"]
            / item["Volume_embalagem"]
        )
        custo_unitario = custo_total / item["Consumo_por_unidade"] \
            if item["Consumo_por_unidade"] > 0 else 0

    elif item["Processo"] == "Empanamento":
        custo_por_kg = (
            item["Preco_embalagem"] / item["Volume_embalagem"]
        )
        custo_unitario = (
            custo_por_kg * item["Consumo_por_unidade"] / 1000
        )

    else:
        continue

    custos_unitarios_preparo[item["Item"]] = custo_unitario

st.markdown("**Custos estimados por unidade**")

for item, custo in custos_unitarios_preparo.items():
    st.write(f"{item}: R$ {custo:.3f} por salgado")



st.subheader("Custos de embalagens")

dados_embalagens = pd.DataFrame([
    {
        "Embalagem": "Caixa grande",
        "Custo": 2.50,
        "Capacidade": 100,
        "Unidade": "mini salgados",
        "Observacao": "Caixa personalizada com logo"
    },
    {
        "Embalagem": "Caixa pequena",
        "Custo": 2.50,
        "Capacidade": 50,
        "Unidade": "mini salgados",
        "Observacao": "Capacidade inicial estimada"
    },
    {
        "Embalagem": "Sacola de papel",
        "Custo": 0.00,
        "Capacidade": 100,
        "Unidade": "mini salgados",
        "Observacao": "Custo ainda não levantado"
    }
])

embalagens = st.data_editor(
    dados_embalagens,
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    key="tabela_embalagens",
    column_config={
        "Custo": st.column_config.NumberColumn(
            "Custo (R$)",
            min_value=0.0,
            format="R$ %.2f"
        ),
        "Capacidade": st.column_config.NumberColumn(
            "Capacidade (unidades)",
            min_value=1,
            step=1
        )
    }
)

st.caption(
    "Os custos e as capacidades são editáveis. "
    "A capacidade da caixa pequena é uma estimativa inicial."
)


st.markdown("### Simulação de embalagem de pedido")

quantidade_pedido = st.number_input(
    "Quantidade de mini salgados do pedido",
    min_value=1,
    value=100,
    step=10,
    key="quantidade_pedido_embalagem"
)

nomes_embalagens = embalagens["Embalagem"].dropna().tolist()

embalagem_escolhida = st.selectbox(
    "Tipo de embalagem",
    nomes_embalagens,
    key="tipo_embalagem_pedido"
)

usar_embalagem = st.checkbox(
    "Incluir custo de embalagem neste pedido",
    value=True
)

if usar_embalagem:
    dados_embalagem = embalagens[
        embalagens["Embalagem"] == embalagem_escolhida
    ]

    if not dados_embalagem.empty:
        embalagem = dados_embalagem.iloc[0]

        capacidade = int(embalagem["Capacidade"])
        custo = float(embalagem["Custo"])

        quantidade_embalagens = int(
            np.ceil(quantidade_pedido / capacidade)
        )

        custo_total_embalagem = quantidade_embalagens * custo

        st.metric(
            "Quantidade de embalagens",
            quantidade_embalagens
        )

        st.metric(
            "Custo total da embalagem",
            f"R$ {custo_total_embalagem:.2f}"
        )

        st.metric(
            "Custo de embalagem por mini salgado",
            f"R$ {custo_total_embalagem / quantidade_pedido:.3f}"
        )
else:
    st.info("Nenhum custo de embalagem será considerado neste pedido.")



with st.expander("🥩 Cadastro e estoque de recheios", expanded=False):

    dados_recheios = pd.DataFrame([
        {
            "Recheio": "Frango",
            "Custo_kg": 0.0,
            "Estoque_kg": 0.0,
            "Origem": "A definir"
        },
        {
            "Recheio": "Carne bovina",
            "Custo_kg": 0.0,
            "Estoque_kg": 0.0,
            "Origem": "A definir"
        },
        {
            "Recheio": "Queijo de manteiga",
            "Custo_kg": 0.0,
            "Estoque_kg": 0.0,
            "Origem": "A definir"
        },
        {
            "Recheio": "Presunto",
            "Custo_kg": 0.0,
            "Estoque_kg": 0.0,
            "Origem": "A definir"
        },
        {
            "Recheio": "Salsicha",
            "Custo_kg": 0.0,
            "Estoque_kg": 0.0,
            "Origem": "A definir"
        }
    ])

    recheios = st.data_editor(
        dados_recheios,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        key="tabela_recheios",
        column_config={
            "Custo_kg": st.column_config.NumberColumn(
                "Custo estimado por kg (R$)",
                min_value=0.0,
                format="R$ %.2f"
            ),
            "Estoque_kg": st.column_config.NumberColumn(
                "Estoque pronto (kg)",
                min_value=0.0,
                format="%.3f"
            ),
            "Origem": st.column_config.TextColumn(
                "Origem do valor"
            )
        }
    )

    st.caption(
        "Os custos ainda precisam ser levantados. "
        "O estoque representa o recheio pronto disponível, "
        "incluindo sobras de preparações anteriores."
    )


    st.markdown("### Resumo do estoque de recheios")

    if not recheios.empty:
        estoque_total = recheios["Estoque_kg"].sum()

        st.metric(
            "Total de recheios disponíveis",
            f"{estoque_total:.3f} kg"
        )

st.divider()

# Organiza os custos por kg
custos_recheios = {}

for _, item in recheios.iterrows():
    nome = str(item["Recheio"]).strip().lower()

    if nome:
        custos_recheios[nome] = float(item["Custo_kg"])

# Calcula o custo de recheio de cada produto
resultados_recheios = []

for _, produto in produtos.iterrows():
    nome_produto = str(produto["Produto"])
    nome_recheio = str(produto["Recheio"]).strip().lower()

    gramas = float(produto["Recheio_g"])
    custo = 0.0

    if "presunto" in nome_recheio and "queijo" in nome_recheio:
        if "mini" in nome_produto.lower():
            gramas_presunto = gramas * 3 / 5
            gramas_queijo = gramas * 2 / 5
        else:
            gramas_presunto = gramas * 2 / 3
            gramas_queijo = gramas * 1 / 3

        custo = (
            gramas_presunto / 1000 * custos_recheios.get("presunto", 0)
            + gramas_queijo / 1000 * custos_recheios.get(
                "queijo de manteiga", 0
            )
        )

    else:
        if "carne" in nome_recheio:
            custo_kg = custos_recheios.get("carne bovina", 0)
            custo = gramas / 1000 * custo_kg

        elif "queijo" in nome_recheio:
            custo_kg = custos_recheios.get("queijo de manteiga", 0)
            custo = gramas / 1000 * custo_kg

        elif "frango" in nome_recheio:
            custo_kg = custos_recheios.get("frango", 0)
            custo = gramas / 1000 * custo_kg

        elif "salsicha" in nome_recheio:
            custo_kg = custos_recheios.get("salsicha", 0)
            custo = gramas / 1000 * custo_kg

        elif "presunto" in nome_recheio:
            custo_kg = custos_recheios.get("presunto", 0)
            custo = gramas / 1000 * custo_kg

    resultados_recheios.append({
        "Produto": nome_produto,
        "Recheio": produto["Recheio"],
        "Quantidade (g)": gramas,
        "Custo do recheio (R$)": custo
    })

resultado_custos_recheios = pd.DataFrame(resultados_recheios)


with st.expander("📊 Detalhamento dos custos de recheios", expanded=False):

    st.markdown("### Custo de recheio por produto")

    st.dataframe(
        resultado_custos_recheios,
        width="stretch",
        hide_index=True,
        column_config={
            "Custo do recheio (R$)": st.column_config.NumberColumn(
                "Custo do recheio (R$)",
                format="R$ %.4f"
            )
        }
    )

    if any(valor == 0 for valor in custos_recheios.values()):
        st.info(
            "Preencha os custos por kg na tabela de recheios "
            "para obter valores reais. Custos ainda não informados "
            "serão considerados como zero nesta simulação."
        )

st.divider()
# Cálculo do custo total por produto

# Obtém o custo médio de cada receita
custos_massa = resultado_receitas.set_index(
    "Receita"
)["Custo médio por unidade (R$)"].to_dict()

# Obtém os custos dos recheios
custos_recheio_produto = resultado_custos_recheios.set_index(
    "Produto"
)["Custo do recheio (R$)"].to_dict()

# Obtém os custos de preparo
custo_oleo = custos_unitarios_preparo.get("Óleo de soja", 0)
custo_farinha_rosca = custos_unitarios_preparo.get(
    "Farinha de rosca", 0
)

resultados_custos_produtos = []

for _, produto in produtos.iterrows():
    nome = str(produto["Produto"])
    preparo = str(produto["Preparo"]).strip().lower()

    # Identifica o custo da massa
    if "pastel" in nome.lower():
        custo_massa = custo_massa_pastel

    elif "empada" in nome.lower():
        if "mini" in nome.lower() and "empada" not in nome.lower():
            custo_massa = custos_massa.get("Mini empada", 0)
        else:
            custo_massa = custos_massa.get("Empada normal", 0)

    elif preparo == "frito":
        custo_massa = custos_massa.get("Fritura", 0)

    elif preparo == "forno":
        custo_massa = custos_massa.get("Forno", 0)

    else:
        custo_massa = 0

    # Ajusta o custo da massa dos minis
    if "mini" in nome.lower():
        nome_normal = nome.lower().replace("mini ", "", 1)

        produto_normal = produtos[
            produtos["Produto"].str.lower() == nome_normal
        ]

        if not produto_normal.empty:
            massa_normal = float(
                produto_normal.iloc[0]["Massa_g"]
            )
            massa_mini = float(produto["Massa_g"])

            if massa_normal > 0:
                custo_massa *= massa_mini / massa_normal

    # Obtém o custo do recheio
    custo_recheio = custos_recheio_produto.get(nome, 0)

    # Identifica se utiliza óleo
    nome_lower = nome.lower()
    
    if preparo == "frito":
        if "mini" in nome_lower:
            custo_fritura = custo_oleo / 2
        else:
            custo_fritura = custo_oleo
    else:
        custo_fritura = 0

    # Identifica se utiliza farinha de rosca

    if (
    "coxinha" in nome_lower
    or (
        "enroladinho" in nome_lower
        and "salsicha" in nome_lower
        and "frito" in nome_lower
    )
    ):
        custo_empanamento = custo_farinha_rosca
    else:
        custo_empanamento = 0

    # Soma todos os custos
    custo_total = (
        custo_massa
        + custo_recheio
        + custo_fritura
        + custo_empanamento
    )

    resultados_custos_produtos.append({
        "Produto": nome,
        "Custo da massa (R$)": custo_massa,
        "Custo do recheio (R$)": custo_recheio,
        "Custo do óleo (R$)": custo_fritura,
        "Custo da farinha de rosca (R$)": custo_empanamento,
        "Custo total (R$)": custo_total
    })

# Cria a tabela final
resultado_custos_produtos = pd.DataFrame(
    resultados_custos_produtos
)


with st.expander("💰 Custo total de produção por produto", expanded=False):

    st.dataframe(
        resultado_custos_produtos,
        width="stretch",
        hide_index=True,
        column_config={
            "Custo da massa (R$)": st.column_config.NumberColumn(
                format="R$ %.4f"
            ),
            "Custo do recheio (R$)": st.column_config.NumberColumn(
                format="R$ %.4f"
            ),
            "Custo do óleo (R$)": st.column_config.NumberColumn(
                format="R$ %.4f"
            ),
            "Custo da farinha de rosca (R$)": st.column_config.NumberColumn(
                format="R$ %.4f"
            ),
            "Custo total (R$)": st.column_config.NumberColumn(
                format="R$ %.4f"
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


with st.expander("🔎 Simular outro cenário", expanded=False):

    st.write(
        "Altere a disponibilidade de ingredientes para "
        "avaliar diferentes condições de produção."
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

st.header("🚀 Otimização da produção")

st.caption(
    "Escolha o tipo de venda e clique no botão abaixo "
    "para descobrir o melhor plano de produção."
)

tipo_venda = st.radio(
    "Qual cenário de venda deseja otimizar?",
    ["Consumo", "Revenda"],
    horizontal=True
)

# Executar otimização
if st.button("🚀 Otimizar produção", type="primary"):

    df = produtos.copy()

    # Incorporar os custos calculados por produto
    df = df.merge(
        resultado_custos_produtos[
            ["Produto", "Custo total (R$)"]
        ],
        on="Produto",
        how="left"
    )

    # Selecionar o preço conforme o cenário de venda
    if tipo_venda == "Consumo":
        df["Preco_venda"] = df["Preco_consumo"]
    else:
        df["Preco_venda"] = df["Preco_revenda"]

    # Utilizar o custo total calculado
    df["Custo_unitario"] = df["Custo total (R$)"]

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
                    st.write("Quantidades encontradas:")

                    tabela_quantidades = pd.DataFrame({
                    "Produto": df["Produto"].values,
                    "Quantidade produzida": quantidades
                    })

                    st.dataframe(
                        tabela_quantidades,
                        hide_index=True,
                        use_container_width=True
                    )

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

                        # Comparação das quantidades produzidas
                        st.write("### Quantidades por método")

                        tabela_comparacao = pd.DataFrame({
                            "Produto": df["Produto"].values,
                            "Simplex Dual": quantidades_continuas,
                            "Programação Inteira": quantidades
                        })

                        tabela_comparacao = tabela_comparacao[
                            (tabela_comparacao["Simplex Dual"] > 0.000001)
                            | (tabela_comparacao["Programação Inteira"] > 0)
                        ]

                        st.dataframe(
                            tabela_comparacao,
                            hide_index=True,
                            use_container_width=True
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


# ==========================================
# SOBRE O SISTEMA E EQUIPE DE DESENVOLVIMENTO
# ==========================================

st.divider()

st.header("ℹ️ Sobre o SAD Salgados")

st.write(
    """
    O SAD Salgados é um Sistema de Apoio à Decisão desenvolvido
    para auxiliar uma vendedora autônoma na gestão da produção
    e comercialização de salgados.

    O sistema permite analisar custos de produção, preços de venda,
    recursos disponíveis e demanda, buscando identificar combinações
    de produção que proporcionem maior lucratividade.

    Para isso, utiliza métodos de Pesquisa Operacional,
    incluindo o Simplex Dual e a Programação Linear Inteira.
    """
)

st.subheader("🛠️ Tecnologias utilizadas")

st.write(
    "Python, Streamlit, Pandas, NumPy, SciPy e Plotly."
)

st.divider()

st.header("👥 Equipe de Desenvolvimento")

st.write("**Integrantes:**")
st.write("- Laian Kevin Silva do Rosário")

st.write("**Curso:** Bacharelado em Sistemas de Informação")
st.write("**Instituição:** Universidade Federal do Rio Grande do Norte (UFRN)")

st.subheader("📧 Contato")

st.write("**E-mail:** kevin.silva.701@ufrn.edu.br")

st.write(
    "**Repositório GitHub:** "
    "[Acessar projeto](https://github.com/LaianKevin/"
    "Sistema-de-Gest-o-e-Apoio-Decis-o-para-Vendedora-Aut-noma-de-Salgados)"
)

