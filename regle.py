import streamlit as st
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# --- Configuration de la page Streamlit ---
st.set_page_config(page_title="Analyse des Règles d'Association", layout="wide")

# --- CSS Personnalisé pour le thème "Orange Sombre" ---
def load_css():
    """Charge le CSS personnalisé pour le style de l'application."""
    css = """
    <style>
        /* --- Thème Général --- */
        [data-testid="stAppViewContainer"] > .main {
            background-color: #2C3E50; /* Bleu ardoise foncé */
        }
        [data-testid="stSidebar"] {
            background-color: #1A2531; /* Bleu ardoise très foncé */
            padding: 10px;
        }
        p, li, label {
            color: #ECF0F1; /* Gris clair */
        }
        /* Titres */
        h1, h2, h3 {
            color: #F39C12; /* Orange vif */
            text-shadow: 1px 1px 2px #111;
        }
        /* Ligne de séparation */
        hr {
            border-top: 1px solid #F39C12;
            margin-top: 2rem;
            margin-bottom: 2rem;
        }

        /* --- Widgets --- */
        /* Boutons */
        .stButton > button {
            border: 2px solid #E67E22;
            border-radius: 10px;
            color: #FFFFFF;
            background-color: #E67E22; /* Orange foncé */
            transition: all 0.2s ease-in-out;
            width: 100%;
            font-weight: bold;
        }
        .stButton > button:hover {
            background-color: #D35400;
            border-color: #D35400;
            transform: scale(1.02);
        }
        /* Expanders */
        [data-testid="stExpander"] {
            background-color: #34495E; /* Bleu ardoise moyen */
            border: 1px solid #F39C12;
            border-radius: 10px;
        }
        [data-testid="stExpander"] summary {
            font-weight: bold;
            color: #ECF0F1;
        }
        /* DataFrames */
        .stDataFrame {
            background-color: #34495E;
            border-radius: 8px;
        }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# --- Fonctions utilitaires (inchangées) ---
@st.cache_data
def load_data(file):
    """Charge les données depuis un fichier CSV ou Excel et utilise la première colonne comme index."""
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file, index_col=0)
        else:
            df = pd.read_excel(file, index_col=0)
        return df
    except Exception as e:
        st.error(f"Erreur lors de la lecture du fichier : {e}")
        return None

@st.cache_data
def transform_data(_df, quant_cols, qual_cols):
    """Applique les transformations : discrétisation pour les variables quantitatives et factorisation pour les qualitatives."""
    df_transformed = _df.copy()
    for col in quant_cols:
        try:
            df_transformed[col] = pd.qcut(df_transformed[col], q=4, labels=[f"{col}_Q{i+1}" for i in range(4)], duplicates='drop')
        except Exception as e:
            st.warning(f"Impossible de discrétiser la colonne '{col}': {e}.")
    for col in qual_cols:
        df_transformed[col] = df_transformed[col].astype('category')
    return df_transformed

@st.cache_data
def get_transactions(_df):
    """Convertit le dataframe en un format transactionnel binaire (one-hot encoding)."""
    df_trans = pd.get_dummies(_df, prefix='', prefix_sep='')
    return df_trans.astype(bool)

# --- Interface de l'application ---

# Chargement du CSS
load_css()

st.title("🚀 Analyse des Règles d'Association")

# --- Barre Latérale ---
with st.sidebar:
    st.header("Paramètres de Contrôle")
    uploaded_file = st.file_uploader("Choisissez un fichier CSV ou Excel", type=["csv", "xlsx"])

if not uploaded_file:
    st.info("Veuillez charger un fichier pour commencer l'analyse.")
    st.stop()

data = load_data(uploaded_file)
if data is None:
    st.stop()

# ==============================================================================
# PARTIE 1 : IMPORTATION DES DONNÉES
# ==============================================================================
st.header("1. Importation des Données")
with st.expander("Afficher les données brutes et le résumé", expanded=True):
    st.write("#### Aperçu des 5 premières lignes (head)")
    st.dataframe(data.head())
    st.write("#### Résumé statistique (summary)")
    st.dataframe(data.describe(include='all').T)

st.markdown("---")

# ==============================================================================
# PARTIE 2 : TRANSFORMATIONS DES DONNÉES
# ==============================================================================
st.header("2. Transformations des Données")
default_quant_cols = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
default_qual_cols = data.select_dtypes(include=['object', 'category']).columns.tolist()

with st.container():
    st.info("Veuillez vérifier les types de variables détectés automatiquement et ajuster si nécessaire.")
    col1, col2 = st.columns(2)
    with col1:
        quant_cols = st.multiselect("Variables quantitatives (à discrétiser)", options=data.columns, default=default_quant_cols)
    with col2:
        qual_cols = st.multiselect("Variables qualitatives (à factoriser)", options=data.columns, default=default_qual_cols)
    
    _, col_btn, _ = st.columns([1, 2, 1])
    with col_btn:
        if st.button("Lancer la Transformation", key="transform_btn"):
            data_transformed = transform_data(data, quant_cols, qual_cols)
            st.session_state['data_transformed'] = data_transformed

if 'data_transformed' in st.session_state:
    with st.expander("Résultats de la transformation", expanded=True):
        st.write("#### Données après transformation")
        st.dataframe(st.session_state['data_transformed'].head())
        st.write("#### Résumé après transformation")
        st.dataframe(st.session_state['data_transformed'].describe(include='all').T)

    st.markdown("---")
    
    # ==============================================================================
    # PARTIE 3 : CONVERSION EN TRANSACTIONS
    # ==============================================================================
    st.header("3. Conversion en Format 'Transactions'")
    data_trans = get_transactions(st.session_state['data_transformed'])
    st.session_state['data_trans'] = data_trans

    with st.expander("Afficher le résumé des transactions", expanded=True):
        item_frequency = data_trans.sum().sort_values(ascending=False)
        item_frequency_percent = (item_frequency / len(data_trans)) * 100
        summary_df = pd.DataFrame({"Fréquence Absolue": item_frequency, "Fréquence Relative (%)": item_frequency_percent})
        
        st.write("#### Résumé des transactions (fréquence des items)")
        st.dataframe(summary_df)
        st.success(f"**Dimensions de la matrice :** {data_trans.shape[0]} transactions, {data_trans.shape[1]} items uniques.")

    st.markdown("---")

    # ==============================================================================
    # PARTIE 4 & 5 : EXTRACTION ET INSPECTION DES RÈGLES
    # ==============================================================================
    st.header("4. Extraction & Inspection des Règles")
    with st.sidebar:
        st.markdown("---")
        st.header("Paramètres Apriori (Partie 4 & 5)")
        supp = st.slider("Support minimum", 0.01, 1.0, 0.10, 0.01, key="supp")
        conf = st.slider("Confiance minimum", 0.1, 1.0, 0.80, 0.05, key="conf")
        maxlen = st.number_input("Taille maximale d'un itemset", min_value=1, value=10, key="maxlen")

    frequent_itemsets = apriori(st.session_state['data_trans'], min_support=supp, use_colnames=True)
    if not frequent_itemsets.empty:
        data_reg = association_rules(frequent_itemsets, metric="confidence", min_threshold=conf)
        data_reg['itemset_len'] = data_reg['antecedents'].apply(len) + data_reg['consequents'].apply(len)
        st.session_state['data_reg'] = data_reg[data_reg['itemset_len'] <= maxlen].copy()

        st.success(f"**Nombre total de règles trouvées :** {len(st.session_state['data_reg'])}")
        
        with st.expander("Inspecter et trier les règles", expanded=True):
            sort_by = st.radio("Trier les règles par :", ('lift', 'confidence', 'support'), index=0, horizontal=True)
            limit = st.number_input("Afficher les (n) premières règles", min_value=1, max_value=len(st.session_state['data_reg']), value=min(10, len(st.session_state['data_reg'])))

            data_triees = st.session_state['data_reg'].sort_values(by=sort_by, ascending=False)
            st.dataframe(data_triees.head(limit).style.format({'antecedents': lambda x: ', '.join(x), 'consequents': lambda x: ', '.join(x)}))
    else:
        st.warning("Aucun itemset fréquent trouvé avec les paramètres actuels. Essayez de diminuer le support.")

    st.markdown("---")

    # ==============================================================================
    # PARTIE 6 : PRÉDICTION D'UN ITEM SPÉCIFIQUE
    # ==============================================================================
    st.header("5. Prédiction d'un Item Spécifique")
    with st.sidebar:
        st.markdown("---")
        st.header("Paramètres pour la Prédiction (Partie 5)")
        pred_supp = st.slider("Support", 0.001, 0.5, 0.05, 0.001, key="pred_supp", format="%.3f")
        pred_conf = st.slider("Confiance", 0.1, 1.0, 0.60, 0.05, key="pred_conf")
        pred_maxlen = st.number_input("Maxlen", min_value=2, value=3, key="pred_maxlen")

    item_a_predire = st.selectbox("Choisissez l'item à prédire (le conséquent/rhs) :", options=st.session_state['data_trans'].columns.tolist())

    _, col_btn_pred, _ = st.columns([1, 2, 1])
    with col_btn_pred:
        if st.button("Trouver les règles pour cet item", key="predict_btn"):
            frequent_itemsets_pred = apriori(st.session_state['data_trans'], min_support=pred_supp, use_colnames=True)
            if not frequent_itemsets_pred.empty:
                all_rules_pred = association_rules(frequent_itemsets_pred, metric="confidence", min_threshold=pred_conf)
                if not all_rules_pred.empty:
                    rules_for_item = all_rules_pred[all_rules_pred['consequents'] == {item_a_predire}]
                    rules_for_item['itemset_len'] = rules_for_item['antecedents'].apply(len) + rules_for_item['consequents'].apply(len)
                    rules_for_item = rules_for_item[rules_for_item['itemset_len'] <= pred_maxlen]
                    
                    if not rules_for_item.empty:
                        st.subheader(f"Règles trouvées menant à '{item_a_predire}'")
                        data_triees_pred = rules_for_item.sort_values(by=['lift', 'confidence'], ascending=False)
                        st.dataframe(data_triees_pred.style.format({'antecedents': lambda x: ', '.join(x), 'consequents': lambda x: ', '.join(x)}))
                    else:
                        st.warning(f"Aucune règle trouvée menant à '{item_a_predire}' avec les paramètres actuels.")
                else:
                    st.warning("Aucune règle générée avec ce niveau de confiance.")
            else:
                st.warning("Aucun itemset fréquent trouvé pour la prédiction avec ce niveau de support.")


