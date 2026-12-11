"""Aide à l'estimation du coût des sinistres automobiles et à la détection de fraude.

Lancement :  streamlit run app_sinistres.py
Prérequis :  avoir exécuté les notebooks de préparation puis de modélisation.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

RACINE = Path(__file__).parent
FICHIER_MODELES = RACINE / "modeles" / "modeles_sinistres.joblib"
DONNEES = RACINE / "donnees_preparees"
INCONNU = "Inconnu"
MARINE, BLEU, GRIS = "#0f2a43", "#1f5fa8", "#c5cfdb"
COULEURS = {"faible": "#2e7d5b", "moyen": "#b7791f", "élevé": "#b3403a"}
NIVEAUX = {"faible": "Faible", "moyen": "Moyen", "élevé": "Élevé"}

# valeurs de la base -> affichage en français (le modèle reçoit toujours la valeur d'origine)
FR = {
    "Multi-vehicle Collision": "Collision multiple", "Single Vehicle Collision": "Collision seule",
    "Vehicle Theft": "Vol du véhicule", "Parked Car": "Véhicule stationné",
    "Major Damage": "Dommages importants", "Minor Damage": "Dommages légers",
    "Total Loss": "Perte totale", "Trivial Damage": "Dommages négligeables",
    "Front Collision": "Choc avant", "Rear Collision": "Choc arrière", "Side Collision": "Choc latéral",
    "Police": "Police", "Fire": "Pompiers", "Ambulance": "Ambulance", "Other": "Autre",
    "YES": "Oui", "NO": "Non",
}
VARIABLES = {
    "months_as_customer": "Ancienneté client", "policy_deductable": "Franchise",
    "policy_annual_premium": "Prime annuelle", "umbrella_limit": "Garantie complémentaire",
    "capital-gains": "Plus-values", "capital-loss": "Moins-values",
    "incident_hour_of_the_day": "Heure du sinistre", "number_of_vehicles_involved": "Véhicules impliqués",
    "bodily_injuries": "Blessés", "witnesses": "Témoins",
    "anciennete_contrat_jours": "Âge du contrat (jours)", "age_vehicule": "Âge du véhicule",
    "csl_par_personne": "Plafond RC par personne", "csl_par_accident": "Plafond RC par accident",
    "total_claim_amount": "Montant total réclamé", "part_blessures": "Part des blessures",
    "part_vehicule": "Part du véhicule", "policy_state": "État du contrat",
    "incident_type": "Type de sinistre", "collision_type": "Type de collision",
    "incident_severity": "Gravité", "authorities_contacted": "Autorité contactée",
    "incident_state": "État du sinistre", "incident_city": "Ville",
    "property_damage": "Dommages à des biens", "police_report_available": "Rapport de police",
    "auto_make": "Marque", "jour_semaine": "Jour de la semaine", "periode_journee": "Moment de la journée",
}

st.set_page_config(page_title="Gestion des sinistres auto", page_icon=":material/shield:", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
.bandeau {background: linear-gradient(100deg,#0f2a43,#1f5fa8); color:#fff; border-radius:12px;
          padding:1.2rem 1.6rem; margin-bottom:1.2rem;}
.bandeau h1 {color:#fff; font-size:1.5rem; margin:0; padding:0;}
.bandeau p {margin:.3rem 0 0; opacity:.85;}
.carte {background:#fff; border:1px solid #dde3ec; border-top:3px solid var(--c); border-radius:10px;
        padding:.9rem 1.1rem; min-height:7.2rem; margin-bottom:.6rem;}
.carte .t {color:#5b6778; font-size:.75rem; text-transform:uppercase; letter-spacing:.05em;}
.carte .v {color:#0f2a43; font-size:1.65rem; font-weight:700; line-height:1.5;}
.carte .n {color:#5b6778; font-size:.8rem;}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stForm"] {background:#fff;}
</style>
""", unsafe_allow_html=True)


def fr(valeur):
    return FR.get(valeur, valeur)


def nombre_fr(x):
    return f"{x:,.0f}".replace(",", "\u202f")


def dollars(x):
    return f"{nombre_fr(x)} $"


def pct(x, decimales=1):
    return f"{x:.{decimales}%}".replace(".", ",").replace("%", " %")


def bandeau(titre, sous_titre):
    st.markdown(f'<div class="bandeau"><h1>{titre}</h1><p>{sous_titre}</p></div>', unsafe_allow_html=True)


def carte(colonne, titre, valeur, note="", couleur=BLEU):
    colonne.markdown(f'<div class="carte" style="--c:{couleur}"><div class="t">{titre}</div>'
                     f'<div class="v">{valeur}</div><div class="n">{note}</div></div>', unsafe_allow_html=True)


def tracer(figure, titre, hauteur=300):
    figure.update_layout(title=dict(text=titre, font=dict(size=15, color=MARINE)), height=hauteur,
                         margin=dict(l=10, r=30, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(color="#1a2433"), showlegend=False, separators=", ")
    figure.update_xaxes(gridcolor="#eef1f5", zeroline=False)
    figure.update_yaxes(gridcolor="#eef1f5", automargin=True)
    with st.container(border=True):
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def barres(serie, format_valeur, couleurs=BLEU):
    """Barres horizontales triées, avec la valeur au bout de chaque barre."""
    serie = serie.sort_values()
    figure = go.Figure(go.Bar(x=serie.values, y=[fr(i) for i in serie.index], orientation="h",
                              marker_color=couleurs, text=[format_valeur(v) for v in serie.values],
                              textposition="outside", cliponaxis=False, hoverinfo="y+text"))
    figure.update_xaxes(visible=False, range=[0, serie.max() * 1.18])
    return figure


# ---------------------------------------------------------------- chargements
@st.cache_resource
def charger_modeles():
    return joblib.load(FICHIER_MODELES)


@st.cache_data(show_spinner="Chargement de la base...")
def charger_base():
    try:
        import kagglehub
        dossier = Path(kagglehub.dataset_download("buntyshah/auto-insurance-claims-data"))
        chemin, source = next(dossier.rglob("insurance_claims.csv")), "Kaggle"
    except Exception:
        chemin, source = RACINE / "insurance_claims.csv", "fichier local"
    brut = pd.read_csv(chemin, sep=None, engine="python")
    return brut.replace("?", np.nan).drop(columns="_c39", errors="ignore"), source


@st.cache_data
def charger_preparees(nom):
    return pd.read_csv(DONNEES / f"{nom}.csv")


# ------------------------------------------------- préparation (même logique que le notebook)
def lire_date(s):
    texte = s.astype(str)
    iso = pd.to_datetime(texte, format="%Y-%m-%d", errors="coerce")
    return iso.fillna(pd.to_datetime(texte, format="%d/%m/%Y", errors="coerce"))


def preparer(brut):
    df = brut.replace("?", np.nan).copy()
    souscription, sinistre = lire_date(df["policy_bind_date"]), lire_date(df["incident_date"])
    df.loc[df["umbrella_limit"] < 0, "umbrella_limit"] = np.nan
    df["anciennete_contrat_jours"] = (sinistre - souscription).dt.days
    df["age_vehicule"] = sinistre.dt.year - df["auto_year"]
    df["jour_semaine"] = sinistre.dt.day_name()
    df["periode_journee"] = pd.cut(df["incident_hour_of_the_day"], bins=[-1, 5, 11, 17, 23],
                                   labels=["nuit", "matin", "apres_midi", "soir"]).astype(str)
    csl = df["policy_csl"].astype(str).str.split("/", expand=True).astype(float)
    df["csl_par_personne"], df["csl_par_accident"] = csl[0], csl[1]
    total = df["total_claim_amount"].replace(0, np.nan)
    df["part_blessures"] = df["injury_claim"] / total
    df["part_vehicule"] = df["vehicle_claim"] / total
    return df


# ---------------------------------------------------------------- prédiction
def predire(brut):
    m = charger_modeles()
    v = m["variables"]
    df = preparer(brut)
    X_cout, X_fraude = df[v["num_cout"] + v["cat"]], df[v["num_fraude"] + v["cat"]]
    cout = m["modele_cout"].predict(X_cout)
    proba = m["modele_fraude"].predict_proba(X_fraude)[:, 1]
    niveaux = np.select([proba >= m["seuil_eleve"], proba >= m["seuil"]], ["élevé", "moyen"], "faible")
    res = pd.DataFrame({
        "cout_estime": cout,
        "cout_bas": np.minimum(m["quantile_bas"].predict(X_cout), cout),
        "cout_haut": np.maximum(m["quantile_haut"].predict(X_cout), cout),
        "proba_fraude": proba,
        "alerte": niveaux,
    }, index=brut.index)
    return res, X_cout, X_fraude


def facteurs(pipeline, X, X_fond, n=5):
    """Les n contributions SHAP les plus fortes pour un dossier."""
    prep, modele = pipeline["prep"], pipeline["modele"]
    A = prep.transform(X)
    if hasattr(modele, "coef_"):
        valeurs = shap.LinearExplainer(modele, prep.transform(X_fond)).shap_values(A)
    else:
        valeurs = shap.TreeExplainer(modele).shap_values(A)
    valeurs = np.asarray(valeurs[1] if isinstance(valeurs, list) else valeurs)
    if valeurs.ndim == 3:
        valeurs = valeurs[:, :, 1]

    # on regroupe les colonnes one-hot par variable d'origine
    contributions = {}
    cat = charger_modeles()["variables"]["cat"]
    for nom, val in zip(prep.get_feature_names_out(), valeurs[0]):
        origine = next((c for c in cat if nom.startswith(c + "_")), nom)
        contributions[origine] = contributions.get(origine, 0) + val
    top = sorted(contributions, key=lambda c: abs(contributions[c]), reverse=True)[:n]
    def texte(c):
        v = X.iloc[0][c]
        if pd.isna(v):
            return INCONNU
        if isinstance(v, (float, np.floating)):
            return pct(v) if c.startswith("part_") else nombre_fr(v)
        return str(fr(v))

    return pd.DataFrame({
        "libelle": [f"{VARIABLES.get(c, c)} : {texte(c)}" for c in top],
        "contribution": [float(contributions[c]) for c in top],
    })


def hors_cas_connus(X):
    """Liste ce que le modèle n'a pas (ou peu) vu pendant l'apprentissage."""
    m = charger_modeles()
    alertes, ligne = [], X.iloc[0]
    for c, (mini, maxi) in m["bornes"].items():
        if c in X and pd.notna(ligne[c]) and not mini <= ligne[c] <= maxi:
            alertes.append(f"{VARIABLES.get(c, c)} : {ligne[c]:,.2f} (connu : {mini:,.2f} à {maxi:,.2f})")
    prep = m["modele_fraude"]["prep"]
    encodeur = prep.named_transformers_["cat"]["encodage"]
    for c, connues in zip(m["variables"]["cat"], encodeur.categories_):
        if pd.notna(ligne[c]) and ligne[c] not in connues:
            alertes.append(f"{VARIABLES.get(c, c)} : « {ligne[c]} » jamais observé")
    return alertes


# ---------------------------------------------------------------- page : dossier
def page_dossier():
    base, _ = charger_base()
    bandeau("Analyse d'un dossier", "Estimation du coût et priorité de contrôle. La décision reste la vôtre.")
    onglet_form, onglet_csv = st.tabs([":material/edit_note: Saisie d'un dossier",
                                       ":material/upload_file: Traitement par lot"])

    def choix(col, libelle, nom, inconnu=False):
        options = sorted(base[nom].dropna().unique().tolist())
        if inconnu:
            options = options + [INCONNU]
        return col.selectbox(libelle, options, format_func=fr)

    def nombre(col, libelle, nom, mini=0, maxi=None):
        return col.number_input(libelle, min_value=mini, max_value=maxi, value=int(base[nom].median()))

    with onglet_form:
        with st.form("dossier"):
            d = {}
            st.markdown("##### :material/car_crash: Sinistre")
            c1, c2, c3, c4 = st.columns(4)
            d["incident_date"] = c1.date_input("Date du sinistre", pd.Timestamp("2015-02-01"),
                                               min_value=pd.Timestamp("1980-01-01"), format="DD/MM/YYYY")
            d["incident_type"] = choix(c2, "Type de sinistre", "incident_type")
            d["collision_type"] = choix(c3, "Type de collision", "collision_type", True)
            d["incident_severity"] = choix(c4, "Gravité", "incident_severity")
            d["incident_state"] = choix(c1, "État du sinistre", "incident_state")
            d["incident_city"] = choix(c2, "Ville", "incident_city")
            d["authorities_contacted"] = choix(c3, "Autorité contactée", "authorities_contacted", True)
            d["incident_hour_of_the_day"] = c4.slider("Heure", 0, 23, 12)
            d["number_of_vehicles_involved"] = c1.number_input("Véhicules impliqués", 1, 10, 1)
            d["bodily_injuries"] = c2.number_input("Blessés", 0, 10, 0)
            d["witnesses"] = c3.number_input("Témoins", 0, 20, 1)
            d["property_damage"] = choix(c4, "Dommages à des biens", "property_damage", True)
            d["police_report_available"] = choix(c1, "Rapport de police", "police_report_available", True)

            st.markdown("##### :material/payments: Montants réclamés")
            st.caption("Utilisés pour le score de fraude uniquement, pas pour l'estimation du coût.")
            c1, c2, c3 = st.columns(3)
            d["injury_claim"] = nombre(c1, "Blessures ($)", "injury_claim")
            d["property_claim"] = nombre(c2, "Biens ($)", "property_claim")
            d["vehicle_claim"] = nombre(c3, "Véhicule ($)", "vehicle_claim")

            with st.expander("Contrat et véhicule", expanded=False, icon=":material/description:"):
                c1, c2, c3, c4 = st.columns(4)
                d["policy_state"] = choix(c1, "État du contrat", "policy_state")
                d["policy_csl"] = choix(c2, "Plafonds RC (milliers $)", "policy_csl")
                d["policy_bind_date"] = c3.date_input("Date de souscription", pd.Timestamp("2005-01-01"),
                                                      min_value=pd.Timestamp("1980-01-01"), format="DD/MM/YYYY")
                d["months_as_customer"] = nombre(c4, "Ancienneté client (mois)", "months_as_customer")
                d["policy_deductable"] = nombre(c1, "Franchise ($)", "policy_deductable")
                d["policy_annual_premium"] = c2.number_input("Prime annuelle ($)", min_value=0.0,
                                                             value=float(base["policy_annual_premium"].median()))
                d["umbrella_limit"] = nombre(c3, "Garantie complémentaire ($)", "umbrella_limit")
                d["capital-gains"] = nombre(c4, "Plus-values ($)", "capital-gains")
                d["capital-loss"] = c1.number_input("Moins-values ($, négatif)", max_value=0,
                                                    value=int(base["capital-loss"].median()))
                d["auto_make"] = choix(c2, "Marque", "auto_make")
                d["auto_year"] = nombre(c3, "Année du véhicule", "auto_year", 1950, 2030)
            envoyer = st.form_submit_button("Analyser le dossier", type="primary", icon=":material/analytics:")

        if envoyer:
            d["total_claim_amount"] = d["injury_claim"] + d["property_claim"] + d["vehicle_claim"]
            if d["incident_date"] < d["policy_bind_date"]:
                st.error("La date du sinistre précède la souscription : vérifiez le dossier.")
            elif "Collision" in d["incident_type"] and d["collision_type"] == INCONNU:
                st.error("Pour une collision, précisez le type de collision.")
            elif "Collision" not in d["incident_type"] and d["collision_type"] != INCONNU:
                st.error("Pour un vol ou un véhicule stationné, choisissez « Inconnu » comme type de collision.")
            elif d["total_claim_amount"] <= 0:
                st.error("Saisissez au moins un montant réclamé.")
            else:
                brut = pd.DataFrame([{k: (np.nan if v == INCONNU else v) for k, v in d.items()}])
                afficher_resultat(brut)

    with onglet_csv:
        with st.container(border=True):
            st.write("Importez un fichier au format de la base Kaggle (mêmes noms de colonnes).")
            fichier = st.file_uploader("Fichier CSV", type="csv")
        if fichier:
            try:
                lot = pd.read_csv(fichier, sep=None, engine="python")
                res, _, _ = predire(lot)
            except Exception as e:
                st.error(f"Fichier illisible ou colonnes manquantes : {e}")
            else:
                sortie = pd.concat([lot[["policy_number"]] if "policy_number" in lot else lot[[]], res], axis=1)
                sortie = sortie.sort_values("proba_fraude", ascending=False)
                tableau_dossiers(sortie)
                st.download_button("Télécharger les résultats", sortie.to_csv(index=False, sep=";"),
                                   "resultats_dossiers.csv", "text/csv", icon=":material/download:")


def tableau_dossiers(df):
    df = df.copy()
    if "alerte" in df:
        df["alerte"] = df["alerte"].map(NIVEAUX)
    for c in ["incident_type", "incident_severity"]:
        if c in df:
            df[c] = df[c].map(fr)
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "policy_number": st.column_config.NumberColumn("N° de contrat", format="%d"),
        "incident_date": "Date", "incident_type": "Type", "incident_severity": "Gravité", "alerte": "Alerte",
        "total_claim_amount": st.column_config.NumberColumn("Montant réclamé ($)", format="localized"),
        "cout_estime": st.column_config.NumberColumn("Coût estimé ($)", format="localized"),
        "cout_bas": st.column_config.NumberColumn("Fourchette basse ($)", format="localized"),
        "cout_haut": st.column_config.NumberColumn("Fourchette haute ($)", format="localized"),
        "proba_fraude": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="percent"),
    })


def jauge(score):
    m = charger_modeles()
    niveau = "élevé" if score >= m["seuil_eleve"] else "moyen" if score >= m["seuil"] else "faible"
    bornes = [0, m["seuil"] * 100, m["seuil_eleve"] * 100, 100]
    teintes = ["#dcefe5", "#f8ead0", "#f4dad8"]
    return go.Figure(go.Indicator(
        mode="gauge+number", value=score * 100, number=dict(suffix=" %", valueformat=".0f"),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=COULEURS[niveau], thickness=0.35),
                   steps=[dict(range=bornes[i:i + 2], color=teintes[i]) for i in range(3)])))


def graphique_facteurs(f, unite):
    f = f.iloc[::-1]
    figure = go.Figure(go.Bar(
        x=f["contribution"], y=f["libelle"], orientation="h",
        marker_color=["#b3403a" if v > 0 else BLEU for v in f["contribution"]],
        hovertemplate="%{y}<br>%{x:+,.2f}" + unite + "<extra></extra>"))
    figure.add_vline(x=0, line_color=GRIS)
    return figure


def afficher_resultat(brut):
    m = charger_modeles()
    res, X_cout, X_fraude = predire(brut)
    r = res.iloc[0]

    st.markdown("### Résultat de l'analyse")
    c1, c2, c3 = st.columns(3)
    carte(c1, "Coût : ordre de grandeur", dollars(r.cout_estime), "Estimation à confirmer par expertise")
    carte(c2, "Fourchette visée à 80 %", f"{nombre_fr(r.cout_bas)} – {dollars(r.cout_haut)}",
          "Intervalle d'incertitude")
    carte(c3, "Priorité de contrôle", NIVEAUX[r.alerte], f"Score {pct(r.proba_fraude, 0)}", COULEURS[r.alerte])

    alertes = hors_cas_connus(X_fraude)
    if alertes:
        st.warning("Dossier hors des cas connus, résultats peu fiables :\n\n- " + "\n- ".join(alertes),
                   icon=":material/warning:")

    g, d = st.columns([1, 2])
    with g:
        tracer(jauge(r.proba_fraude), "Score de fraude", 320)
    with d:
        f = facteurs(m["modele_fraude"], X_fraude, charger_preparees("fraude_train")[X_fraude.columns])
        tracer(graphique_facteurs(f, ""), "Facteurs de l'alerte", 320)
    f = facteurs(m["modele_cout"], X_cout, charger_preparees("cout_train")[X_cout.columns])
    tracer(graphique_facteurs(f, " $"), "Facteurs du coût estimé ($)", 300)
    st.caption("Rouge : augmente la valeur. Bleu : la diminue. Le score sert à trier les contrôles ; "
               "il n'est pas calibré et ne prouve pas une fraude.")

    fiche = pd.concat([brut, res], axis=1).T.rename(columns={0: "valeur"})
    st.download_button("Télécharger la fiche du dossier", fiche.to_csv(sep=";"),
                       "fiche_dossier.csv", "text/csv", icon=":material/download:")


# ---------------------------------------------------------------- page : tableau de bord
def page_tableau():
    base, _ = charger_base()
    bandeau("Tableau de bord", "Suivi des coûts, des alertes et des dossiers à contrôler.")
    with st.container(border=True):
        colonnes = st.columns(3)
        filtres = {}
        for col, nom in zip(colonnes, ["incident_state", "incident_type", "incident_severity"]):
            filtres[nom] = col.multiselect(VARIABLES[nom], sorted(base[nom].unique()), format_func=fr,
                                           placeholder="Tous")
    df = base
    for colonne, valeurs in filtres.items():
        if valeurs:
            df = df[df[colonne].isin(valeurs)]
    if df.empty:
        st.info("Aucun dossier pour ces filtres.")
        return

    res, _, _ = predire(df)
    signales = res["alerte"].ne("faible").sum()
    k = st.columns(4)
    carte(k[0], "Dossiers", nombre_fr(len(df)), f"{pct(len(df) / len(base), 0)} de la base")
    carte(k[1], "Coût moyen réclamé", dollars(df["total_claim_amount"].mean()),
          f"Total : {nombre_fr(df['total_claim_amount'].sum() / 1e6)} M$")
    carte(k[2], "Fraude déclarée", pct(df["fraud_reported"].eq("Y").mean()), "Historique de la base",
          COULEURS["élevé"])
    carte(k[3], "Alertes à traiter", nombre_fr(signales), f"{pct(signales / len(df), 0)} des dossiers",
          COULEURS["moyen"])
    if len(df) < 30:
        st.warning("Moins de 30 dossiers : les moyennes et les taux sont peu fiables.")

    g, d = st.columns(2)
    with g:
        tracer(barres(df.groupby("incident_type")["total_claim_amount"].median(), dollars),
               "Coût médian par type de sinistre")
        tracer(barres(df["incident_state"].value_counts(), nombre_fr), "Dossiers par État")
    with d:
        tracer(barres(df.groupby("incident_severity")["fraud_reported"].apply(lambda s: s.eq("Y").mean()), pct),
               "Taux de fraude déclarée par gravité")
        compte = res["alerte"].value_counts().reindex(NIVEAUX, fill_value=0)
        figure = go.Figure(go.Pie(labels=list(NIVEAUX.values()), values=compte.values, hole=0.65, sort=False,
                                  marker_colors=[COULEURS[n] for n in NIVEAUX], textinfo="label+percent"))
        tracer(figure, "Répartition des niveaux d'alerte")

    st.markdown("### Dossiers à contrôler en priorité")
    st.caption("Scores sur la base historique, dont 80 % a servi à l'apprentissage : "
               "ils y paraissent meilleurs que sur de nouveaux dossiers.")
    colonnes = ["policy_number", "incident_date", "incident_type", "incident_severity", "total_claim_amount"]
    liste = pd.concat([df[colonnes], res[["proba_fraude", "alerte"]]], axis=1)
    liste = liste[liste["alerte"] != "faible"].sort_values("proba_fraude", ascending=False)
    tableau_dossiers(liste)
    st.download_button("Télécharger la liste des alertes", liste.to_csv(index=False, sep=";"),
                       "alertes.csv", "text/csv", icon=":material/download:")


# ---------------------------------------------------------------- page : performances
def page_performances():
    bandeau("Performances et limites", "Ce que les modèles savent faire, et ce qu'ils ne savent pas faire.")
    m = charger_modeles()
    train_c, test_c = charger_preparees("cout_train"), charger_preparees("cout_test")
    test_f = charger_preparees("fraude_test")

    X = test_c.drop(columns="cible")
    pred = m["modele_cout"].predict(X)
    mae = np.abs(test_c["cible"] - pred).mean()
    medianes = train_c.groupby("incident_type")["cible"].median()
    reference = np.abs(test_c["cible"] - X["incident_type"].map(medianes)).mean()
    couverture = test_c["cible"].between(np.minimum(m["quantile_bas"].predict(X), pred),
                                         np.maximum(m["quantile_haut"].predict(X), pred)).mean()

    alerte = m["modele_fraude"].predict_proba(test_f.drop(columns="cible"))[:, 1] >= m["seuil"]
    vrais = (alerte & test_f["cible"].eq(1)).sum()
    precision, rappel = vrais / max(alerte.sum(), 1), vrais / test_f["cible"].sum()
    gain = 1 - mae / reference

    g, d = st.columns(2)
    with g.container(border=True):
        st.markdown("#### Estimation du coût")
        c = st.columns(3)
        carte(c[0], "Erreur moyenne", dollars(mae), "Jeu de test")
        carte(c[1], "Gain", pct(gain), "Sur la médiane par type",
              COULEURS["faible"] if gain >= 0.10 else COULEURS["élevé"])
        carte(c[2], "Couverture", pct(couverture, 0), "Fourchette (visé 80 %)")
        if gain < 0.10:
            st.error("Seuil du cahier des charges non atteint (gain de 10 % attendu).", icon=":material/cancel:")
    with d.container(border=True):
        st.markdown("#### Détection de fraude")
        c = st.columns(2)
        carte(c[0], "Précision", pct(precision, 0), "Seuil : 50 %")
        carte(c[1], "Rappel", pct(rappel, 0), "Seuil : 70 %")
        if precision >= 0.50 and rappel >= 0.70:
            st.success("Seuils atteints sur le test. La validation croisée donne une précision plus basse.",
                       icon=":material/check_circle:")
        else:
            st.error("Seuils non atteints sur le test.", icon=":material/cancel:")
    with st.container(border=True):
        st.markdown("#### Limites à connaître")
        st.markdown(f"""
- Base de {nombre_fr(len(train_c) + len(test_c))} dossiers américains, sinistres de début 2015.
- Le coût est un ordre de grandeur : le modèle sépare surtout les petits et les gros dossiers.
- Le score de fraude dépend fortement de la gravité du sinistre.
- La fraude « déclarée » est reprise de la base : sa méthode de constat est inconnue.
- La décision reste celle du gestionnaire. Aucun refus ni paiement automatique.
""")


# ---------------------------------------------------------------- navigation
def main():
    if not FICHIER_MODELES.exists() or not DONNEES.exists():
        st.error("Modèles introuvables. Exécutez d'abord les notebooks de préparation et de modélisation, "
                 "puis placez ce script dans le même dossier.")
        st.stop()
    page = st.navigation([
        st.Page(page_dossier, title="Analyse d'un dossier", icon=":material/search:", default=True),
        st.Page(page_tableau, title="Tableau de bord", icon=":material/dashboard:"),
        st.Page(page_performances, title="Performances et limites", icon=":material/verified:"),
    ])
    _, source = charger_base()
    st.sidebar.markdown("### Sinistres Auto\nAide à la décision")
    st.sidebar.caption(f"Source des données : {source}")
    st.sidebar.caption("Prototype · usage interne")
    page.run()


main()
