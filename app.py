import streamlit as st
import datetime
import tempfile
import os
import pandas as pd
import plotly.express as px
from database import (
    init_db, 
    get_all_detections, 
    get_aggregated_detections_by_video, 
    get_aggregated_detections_for_groq,
    execute_read_query
)
from video_processor import process_video_generator
import groq_client

# Configuração da aba do navegador web
st.set_page_config(page_title="GowCounter", layout="wide", page_icon="🚦")

def local_css():
    # Injeta CSS (estilos modernos em blocos escuros) na plataforma UI do Streamlit
    st.markdown("""
    <style>
    .metric-card {
        background-color: #1E1E1E;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        text-align: center;
        margin-bottom: 20px;
        color: white;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: #4CAF50;
    }
    .metric-label {
        font-size: 1.2rem;
        color: #BDBDBD;
        text-transform: uppercase;
        font-weight: 500;
    }
    
    div[data-testid="stSidebarNav"] {
        padding-top: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)

def main():
    local_css()
    st.sidebar.title("🚦 GowCounter")
    
    # Gerenciamento de chaves do Groq na barra lateral
    st.sidebar.markdown("---")
    st.sidebar.subheader("Configurações do Groq")
    
    env_key = os.environ.get("GROQ_API_KEY")
    if env_key:
        st.sidebar.success("Chave carregada via .env")
        # Permite sobrescrever
        groq_api_key = st.sidebar.text_input("Sobrescrever Chave API", type="password", key="groq_key_input")
    else:
        groq_api_key = st.sidebar.text_input("Chave API do Groq", type="password", key="groq_key_input")
        
    if groq_api_key:
        st.session_state['groq_api_key'] = groq_api_key
    elif env_key:
        st.session_state['groq_api_key'] = env_key
        
    modelo_selecionado = st.sidebar.selectbox(
        "Modelo do Groq",
        ["llama-3.1-8b-instant", "llama-3.1-70b-versatile", "gemma2-9b-it"],
        key="groq_model"
    )
    st.sidebar.markdown("---")
    
    pagina = st.sidebar.radio("Navegação", ["Processamento de Vídeo", "Dashboard de Resultados", "Assistente IA de Tráfego"])
    
    # Inicia e verifica se a tabela de dados está preparada pra receber estatísticas
    init_db()
    
    if pagina == "Processamento de Vídeo":
        show_processing_page()
    elif pagina == "Dashboard de Resultados":
        show_dashboard_page()
    else:
        show_chat_page()

def show_processing_page():
    st.title("Processamento Automático de Veículos e Pessoas")
    st.markdown("Faça o upload do vídeo da rua/estrada e defina o período de gravação exato do vídeo. O GowCounter fará a contagem e interpolação matemática de que horas exatas o item detectado passou por ali.")
    
    # Campo formulário isolando Inputs Data e Hora Originais
    with st.form("upload_form"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Início da Gravação")
            start_date = st.date_input("Data de Início", datetime.date.today())
            start_time_input = st.time_input("Hora de Início", datetime.time(8, 0))
        with col2:
            st.subheader("Fim da Gravação")
            end_date = st.date_input("Data de Fim", datetime.date.today())
            end_time_input = st.time_input("Hora de Fim", datetime.time(9, 0))
            
        uploaded_file = st.file_uploader("Escolha um arquivo de vídeo (MP4, AVI, MOV)", type=["mp4", "avi", "mov", "mkv"])
        
        submit_button = st.form_submit_button("Iniciar Processamento Inteligente", use_container_width=True)

    start_dt = datetime.datetime.combine(start_date, start_time_input)
    end_dt = datetime.datetime.combine(end_date, end_time_input)

    if submit_button:
        if end_dt <= start_dt:
            st.error("ERRO: A Data/Hora final de gravação do vídeo tem de ser maior que a Inicial.")
            return

        if uploaded_file is None:
            st.error("ERRO: Faça o upload de um vídeo antes de mandar processar.")
            return

        st.info("Vídeo enviado com sucesso. Iniciando rede neural YOLOv8...")
        
        # Salva vídeo em um compartimento alocado temporariamente (deletado em sequência para não encher SSD de tralha)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tfile:
            tfile.write(uploaded_file.read())
            tmp_path = tfile.name
            
        progress_bar = st.progress(0)
        status_text = st.empty()
        frame_window = st.empty()
        
        try:
            # Captura a função generator lá de video_processor, em que traz cada frame gerado de lá pra cá "yield loop"
            for frame, f_idx, t_frames in process_video_generator(tmp_path, uploaded_file.name, start_dt, end_dt):
                if t_frames > 0:
                    # Trava visual da barra limitando o cálculo de Progresso entre 0% a 100%
                    progress = min(max(f_idx / t_frames, 0.0), 1.0)
                    progress_bar.progress(progress)
                status_text.text(f"Mapeando e Escaneando Trânsito: Frame {f_idx} de {t_frames}...")
                
                # Imprime no canvas principal a imagem renderizada com os marcadores Coloridos!
                frame_window.image(frame, channels="RGB", use_container_width=True)
                
            st.success("Tudo mapeado e salvo no banco de dados. Abra a aba 'Dashboard' pra ver os números completos.")
            
            # Chamar a API do Groq para análise instantânea se a chave estiver configurada
            api_key = st.session_state.get('groq_api_key') or os.environ.get("GROQ_API_KEY")
            if api_key:
                st.markdown("---")
                with st.spinner("🤖 Groq IA está analisando os dados do tráfego deste vídeo..."):
                    dados_video = get_aggregated_detections_by_video(uploaded_file.name)
                    if dados_video and len(dados_video) > 1: # Verifica se há detecções além da chave video_name
                        modelo_selecionado = st.session_state.get('groq_model', 'llama-3.1-8b-instant')
                        relatorio = groq_client.analisar_video_atual(dados_video, api_key=api_key, model=modelo_selecionado)
                        st.markdown(f"""
                        <div style="background-color: #1E1E1E; padding: 25px; border-radius: 10px; border-left: 5px solid #00F0FF; margin-top: 15px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);">
                            <h3 style="color: #00F0FF; margin-top: 0; font-family: 'Outfit', sans-serif;">📋 Relatório de Tráfego Inteligente (Groq IA)</h3>
                            <div style="color: #E0E0E0; font-size: 1.05rem; line-height: 1.6; font-family: 'Inter', sans-serif;">
                                {relatorio}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.warning("Não foram detectados veículos ou pedestres suficientes neste vídeo para gerar um relatório inteligente.")
            else:
                st.info("💡 Dica: Insira sua Chave API do Groq na barra lateral para gerar relatórios analíticos automáticos via Inteligência Artificial.")
        except Exception as e:
            st.error(f"Erro no cérebro da engine: {e}")
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except:
                    pass

def render_metric_card(label, value):
    # Formatação especial renderizando DIV HTML bruta preenchida pelos blocos
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)

def show_dashboard_page():
    st.title("Dashboard Estratégico de Contagem")
    
    # Puxa histórico SQL formatado como base Pandas e verifica lixo
    df = get_all_detections()
    if df.empty:
        st.warning("O banco tá zerado na memória atual. Processe o vídeo de trânsito em Processamento de Vídeo primeiro.")
        return
        
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    min_date = df['timestamp'].dt.date.min()
    max_date = df['timestamp'].dt.date.max()
    
    # Filtro Lateral em formato de Calendário interativo
    st.sidebar.subheader("Filtros Dashboard")
    selected_date = st.sidebar.date_input("Filtrar e Explorar os Dados de:", max_date, min_value=min_date, max_value=max_date)
    
    mask = df['timestamp'].dt.date == selected_date
    filtered_df = df[mask].copy()
    
    if filtered_df.empty:
        st.info(f"O banco de dados apontou silêncio: não detectamos nada na data exata de {selected_date.strftime('%d/%m/%Y')}.")
        return
        
    st.subheader(f"Visão Geral: {selected_date.strftime('%d/%m/%Y')}")
    
    # Filtragem dos KPIs Individuais do dia
    pessoas_count = len(filtered_df[filtered_df['class_name'] == 'Pessoa'])
    carros_count = len(filtered_df[filtered_df['class_name'] == 'Automóvel'])
    bikes_count = len(filtered_df[filtered_df['class_name'] == 'Bicicleta'])
    motos_count = len(filtered_df[filtered_df['class_name'] == 'Moto'])
    
    # Formatação de Quadro com 4 Colunas Emparelhadas pra comportar as Motos
    col1, col2, col3, col4 = st.columns(4)
    with col1: render_metric_card("Automóveis", carros_count)
    with col2: render_metric_card("Motos", motos_count)
    with col3: render_metric_card("Bicicletas", bikes_count)
    with col4: render_metric_card("Pessoas", pessoas_count)
    
    st.markdown("---")
    
    # Consolidação dos Dados Plotados agrupados com quebra de tempo - Traçado Gráfico Linha
    filtered_df['hour'] = filtered_df['timestamp'].dt.hour
    hourly_counts = filtered_df.groupby(['hour', 'class_name']).size().reset_index(name='contagem')
    
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.markdown("### Tráfego por Hora")
        if not hourly_counts.empty:
            # Utiliza a Plotly.JS nativa pro FrontEnd re-renderizar em gráficos estéticos com Mouse-Hover
            fig_line = px.line(hourly_counts, x='hour', y='contagem', color='class_name', markers=True,
                               labels={'hour': 'Hora do Dia', 'contagem': 'Qtd. Detectada', 'class_name': 'Tipo do Item'})
            fig_line.update_xaxes(dtick=1)
            fig_line.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                                   legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.write("Sem dados suficientes para construir tendências na linha gráfica.")
            
    with col_chart2:
        st.markdown("### Distribuição Total do Fluxo no Dia")
        class_counts = filtered_df['class_name'].value_counts().reset_index()
        class_counts.columns = ['class_name', 'contagem']
        if not class_counts.empty:
            # Gráfico Pizza vazado em Donut com cores relaxantes 
            fig_pie = px.pie(class_counts, values='contagem', names='class_name', hole=0.5,
                             color_discrete_sequence=px.colors.qualitative.Pastel)
            fig_pie.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
            st.plotly_chart(fig_pie, use_container_width=True)
            
    # Adicionando seção de análise do Groq no Dashboard
    st.markdown("---")
    st.subheader("💡 Insights de Mobilidade e Tráfego (Groq IA)")
    
    api_key = st.session_state.get('groq_api_key') or os.environ.get("GROQ_API_KEY")
    if not api_key:
        st.info("💡 Para gerar estudos automáticos de mobilidade e recomendações para o dia de hoje, configure sua Chave API do Groq na barra lateral.")
    else:
        modelo_selecionado = st.session_state.get('groq_model', 'llama-3.1-8b-instant')
        
        col_btn1, col_btn2 = st.columns([1, 3])
        with col_btn1:
            gerar_insight = st.button("Gerar Análise Estratégica do Dia", use_container_width=True)
            
        if gerar_insight:
            with st.spinner("🤖 Groq IA analisando histórico e gerando insights viários..."):
                dados_historicos = get_aggregated_detections_for_groq(selected_date.strftime('%Y-%m-%d'))
                insights = groq_client.gerar_insights_historicos(dados_historicos, selected_date.strftime('%d/%m/%Y'), api_key=api_key, model=modelo_selecionado)
                
                st.markdown(f"""
                <div style="background-color: #1E1E1E; padding: 25px; border-radius: 10px; border-left: 5px solid #FF007F; margin-top: 15px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);">
                    <h3 style="color: #FF007F; margin-top: 0; font-family: 'Outfit', sans-serif;">📊 Estudo de Mobilidade Urbana (Groq IA)</h3>
                    <div style="color: #E0E0E0; font-size: 1.05rem; line-height: 1.6; font-family: 'Inter', sans-serif;">
                        {insights}
                    </div>
                </div>
                """, unsafe_allow_html=True)

def show_chat_page():
    st.title("🤖 Assistente IA de Tráfego")
    st.markdown("Converse com a inteligência artificial do Groq sobre todos os dados de tráfego salvos em nosso banco de dados SQLite.")
    
    api_key = st.session_state.get('groq_api_key') or os.environ.get("GROQ_API_KEY")
    if not api_key:
        st.warning("⚠️ Chave de API do Groq não configurada. Por favor, configure sua chave na barra lateral para usar o chatbot.")
        return
        
    modelo_selecionado = st.session_state.get('groq_model', 'llama-3.1-8b-instant')
    
    # Inicializar histórico de conversas do Streamlit na session_state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
        
    # Adicionar botão para limpar chat na barra lateral
    st.sidebar.subheader("Ações do Assistente")
    if st.sidebar.button("Limpar Histórico da Conversa", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()
        
    # Renderizar conversas anteriores
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
    # Capturar novo prompt do usuário
    if prompt := st.chat_input("Ex: Qual o horário com maior tráfego geral? Ou faça uma sugestão de ciclovia..."):
        # Mostrar mensagem do usuário imediatamente
        with st.chat_message("user"):
            st.markdown(prompt)
            
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        
        # Responder
        with st.chat_message("assistant"):
            # Primeiro, tentar gerar a query SQL para responder com precisão
            with st.spinner("🤖 Analisando a pergunta e mapeando o banco..."):
                query_sql = groq_client.gerar_sql_para_pergunta(
                    pergunta=prompt,
                    historico_chat=st.session_state.chat_history[:-1],
                    api_key=api_key,
                    model=modelo_selecionado
                )
                
            # Verificar se foi gerada uma query SQL válida
            if query_sql and query_sql.strip().upper() != "NONE" and not query_sql.startswith("Erro"):
                # Mostrar ao usuário a consulta gerada de forma sutil
                st.caption(f"🔍 *Consulta SQL gerada para obter dados:* `{query_sql}`")
                
                with st.spinner("📊 Consultando banco de dados SQLite..."):
                    try:
                        # Executar a query de forma segura
                        dados_obtidos = execute_read_query(query_sql)
                        
                        # Sintetizar resposta final baseada nos dados reais retornados
                        resposta = groq_client.sintetizar_resposta_com_dados(
                            pergunta=prompt,
                            sql_query=query_sql,
                            sql_result=dados_obtidos,
                            historico_chat=st.session_state.chat_history[:-1],
                            api_key=api_key,
                            model=modelo_selecionado
                        )
                    except Exception as e:
                        # Fallback em caso de erro na execução da query gerada
                        st.caption(f"⚠️ *Erro na consulta automática, recorrendo ao resumo geral:* {str(e)}")
                        dados_contexto = get_aggregated_detections_for_groq()
                        resposta = groq_client.responder_pergunta_chat(
                            pergunta=prompt,
                            historico_chat=st.session_state.chat_history[:-1],
                            dados_contexto=dados_contexto,
                            api_key=api_key,
                            model=modelo_selecionado
                        )
            else:
                # Se for "NONE" ou erro de geração, usar o chatbot de conversação geral com resumo estático
                with st.spinner("💬 Formulando resposta..."):
                    dados_contexto = get_aggregated_detections_for_groq()
                    resposta = groq_client.responder_pergunta_chat(
                        pergunta=prompt,
                        historico_chat=st.session_state.chat_history[:-1],
                        dados_contexto=dados_contexto,
                        api_key=api_key,
                        model=modelo_selecionado
                    )
            
            st.markdown(resposta)
                
        st.session_state.chat_history.append({"role": "assistant", "content": resposta})

if __name__ == "__main__":
    main()
