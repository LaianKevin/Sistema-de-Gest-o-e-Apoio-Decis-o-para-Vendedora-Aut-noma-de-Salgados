
import streamlit as st

# Configuração da página
st.set_page_config(
    page_title="SAD Salgados",
    page_icon="🥟",
    layout="wide"
)

# Título
st.title("🥟 SAD Salgados")

st.subheader("Sistema de Apoio à Decisão")

st.write(
    "Sistema para auxiliar na gestão de pedidos, "
    "precificação, estoque e logística de salgados."
)

# Indicadores iniciais
col1, col2, col3, col4 = st.columns(4)

col1.metric("Pedidos", "0")
col2.metric("Vendas", "R$ 0,00")
col3.metric("Custos", "R$ 0,00")
col4.metric("Lucro", "R$ 0,00")

st.divider()

st.header("Bem-vindo ao sistema!")

st.info(
    "Utilize o menu lateral para acessar as funcionalidades "
    "de gestão do negócio."
)

st.caption("SAD Salgados - Projeto acadêmico")
