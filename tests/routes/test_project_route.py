"""Tests des routes de gestion des projets : accueil, création, sélection, suppression."""

import json

import pandas as pd
import pytest

from app.services.project_service import create_project_structure
import app.routes.project_route as project_route


def projet_courant(racine):
    return json.loads((racine / "config.json").read_text())["CURRENT_PROJECT_NAME"]


def definir_projet_courant(racine, nom):
    (racine / "config.json").write_text(
        json.dumps({"CURRENT_PROJECT_NAME": nom, "LAST_MODEL_PATH": ""}))


# --- Accueil -------------------------------------------------------------------------

def test_accueil_affiche_les_projets_existants(client, espace_projets):
    create_project_structure("manuscrits")
    reponse = client.get("/")
    assert reponse.status_code == 200
    assert "manuscrits" in reponse.get_data(as_text=True)


# --- Création et sélection d'un projet ---------------------------------------------

def test_creer_un_projet(client, espace_projets):
    reponse = client.post("/accueil_projet", data={"nom": "manuscrits"})

    assert reponse.status_code == 200
    assert (espace_projets / "projects" / "manuscrits" / "image_inputs" / "ground_truth_images").is_dir()
    assert projet_courant(espace_projets) == "manuscrits"


def test_creer_un_projet_avec_accents_refuse(client, espace_projets):
    reponse = client.post("/accueil_projet", data={"nom": "Lettrines_médiévales"})
    assert reponse.status_code == 302
    assert list((espace_projets / "projects").iterdir()) == []


def test_creer_un_projet_deja_existant(client, espace_projets):
    create_project_structure("manuscrits")
    definir_projet_courant(espace_projets, "incunables")

    reponse = client.post("/accueil_projet", data={"nom": "manuscrits"})

    assert reponse.status_code == 200
    assert projet_courant(espace_projets) == "incunables"  # inchangé


def test_choisir_un_projet_existant(client, espace_projets):
    create_project_structure("manuscrits")
    reponse = client.post("/accueil_projet", data={"projet_existant": "manuscrits"})
    assert reponse.status_code == 200
    assert projet_courant(espace_projets) == "manuscrits"


def test_choisir_un_projet_qui_n_existe_pas(client, espace_projets):
    # La liste déroulante n'accepte que les projets existants.
    reponse = client.post("/accueil_projet", data={"projet_existant": "inexistant"})
    assert reponse.status_code == 302
    assert not (espace_projets / "projects" / "inexistant").exists()


@pytest.mark.parametrize(
    "nom",
    ["../evasion", "sous/dossier", ".", "..", "nom avec espaces", "nom\nretour"],
    ids=["remonte_d_un_niveau", "slash", "point", "point_point", "espaces", "retour_ligne"],
)
def test_creer_un_projet_nom_invalide(client, espace_projets, nom):
    reponse = client.post("/accueil_projet", data={"nom": nom})

    assert reponse.status_code == 302  # renvoyé vers l'accueil avec un message
    assert not (espace_projets / "evasion").exists()
    assert list((espace_projets / "projects").iterdir()) == []
    assert not (espace_projets / "config.json").exists()


def test_accueil_projet_sans_projet_courant_redirige(client, espace_projets):
    reponse = client.get("/accueil_projet")
    assert reponse.status_code == 302
    assert reponse.headers["Location"] == "/"


def test_retour_au_projet_affiche_le_projet_courant(client, espace_projets):
    # Lien « Retour au projet » (simple GET) : on retrouve la page du projet courant.
    create_project_structure("test_pipeline")
    definir_projet_courant(espace_projets, "test_pipeline")

    reponse = client.get("/accueil_projet")

    assert reponse.status_code == 200
    assert "test_pipeline" in reponse.get_data(as_text=True)


def test_retour_au_projet_supprime_redirige(client, espace_projets):
    # Le projet courant n'existe plus (supprimé à la main) : retour à l'accueil.
    definir_projet_courant(espace_projets, "projet_disparu")
    reponse = client.get("/accueil_projet")
    assert reponse.status_code == 302
    assert not (espace_projets / "projects" / "projet_disparu").exists()


# --- Gestion des modèles --------------------------------------------------------------

def test_gestion_modeles_sans_modele(client, espace_projets):
    create_project_structure("manuscrits")
    definir_projet_courant(espace_projets, "manuscrits")
    assert client.get("/gestion_modeles").status_code == 200


def test_gestion_modeles_affiche_le_lien_de_telechargement(client, espace_projets):
    create_project_structure("manuscrits")
    definir_projet_courant(espace_projets, "manuscrits")
    poids = espace_projets / "output" / "train" / "manuscrits_20260301_101500" / "weights"
    poids.mkdir(parents=True)
    (poids / "best.pt").write_bytes(b"")
    pd.DataFrame({"model_name": ["manuscrits_20260301_101500"]}).to_csv(
        espace_projets / "projects" / "manuscrits" / "manuscrits.csv", index=False)

    page = client.get("/gestion_modeles").get_data(as_text=True)

    assert "Download" in page
    assert "Erreur avec le modèle" not in page


# --- Suppression ----------------------------------------------------------------------

def test_suppression_refuse_un_simple_lien(client, espace_projets):
    # Visiter l'URL (lien, historique, préchargement) ne doit rien supprimer.
    create_project_structure("manuscrits")
    definir_projet_courant(espace_projets, "manuscrits")

    reponse = client.get("/suppression_projet")

    assert reponse.status_code == 405  # « méthode non autorisée »
    assert (espace_projets / "projects" / "manuscrits").is_dir()


def test_suppression_supprime_le_projet_courant(client, espace_projets):
    create_project_structure("manuscrits")
    create_project_structure("incunables")
    definir_projet_courant(espace_projets, "manuscrits")

    reponse = client.post("/suppression_projet")

    assert reponse.status_code == 302
    assert not (espace_projets / "projects" / "manuscrits").exists()
    assert (espace_projets / "projects" / "incunables").is_dir()
    # Le projet supprimé n'est plus le projet courant.
    assert projet_courant(espace_projets) == ""


def test_suppression_sans_projet_courant_ne_supprime_rien(client, espace_projets):
    # Cas du config.json absent ou vide : load_current_project() renvoie "".
    create_project_structure("manuscrits")
    (espace_projets / "data" / "manuscrits").mkdir(parents=True)

    reponse = client.post("/suppression_projet")

    assert reponse.status_code == 302
    assert (espace_projets / "projects" / "manuscrits").is_dir()
    assert (espace_projets / "data" / "manuscrits").is_dir()


def test_suppression_exige_le_jeton_csrf(app, client, espace_projets):
    # Avec la protection CSRF active (comme dans l'app réelle), une requête POST
    # venue d'ailleurs que du formulaire de confirmation ne supprime rien.
    app.config["WTF_CSRF_ENABLED"] = True
    create_project_structure("manuscrits")
    definir_projet_courant(espace_projets, "manuscrits")

    client.post("/suppression_projet")

    assert (espace_projets / "projects" / "manuscrits").is_dir()


def test_bouton_de_suppression_envoie_un_formulaire(client, espace_projets):
    # Le bouton « Supprimer définitivement » (partials/corpus.html) doit envoyer un POST, pas suivre un lien.
    page = client.post("/accueil_projet", data={"nom": "manuscrits"}).get_data(as_text=True)
    assert 'action="/suppression_projet"' in page
    assert 'href="/suppression_projet"' not in page

def test_suppression_supprime_aussi_les_projets_label_studio(client, espace_projets, mocker):
    suppression_ls = mocker.patch.object(project_route, "delete_ls_projects", return_value=["manuscrits"])
    create_project_structure("manuscrits")
    definir_projet_courant(espace_projets, "manuscrits")

    client.post("/suppression_projet")

    suppression_ls.assert_called_once_with("manuscrits")

def test_suppression_si_label_studio_n_est_pas_lance(client, espace_projets, mocker):
    # Le projet TiamaT est supprimé quand même, et l'utilisateur est prévenu.
    mocker.patch.object(project_route, "delete_ls_projects", side_effect=RuntimeError("Label Studio n'est pas lancé"))
    flash = mocker.spy(project_route, "flash")
    create_project_structure("manuscrits")
    definir_projet_courant(espace_projets, "manuscrits")

    reponse = client.post("/suppression_projet")

    assert reponse.status_code == 302
    assert not (espace_projets / "projects" / "manuscrits").exists()
    assert "Label Studio n'est pas lancé" in flash.call_args.args[0]


def test_suppression_refusee_ne_touche_pas_label_studio(client, espace_projets, mocker):
    # Sans projet courant valide, rien n'est supprimé, ni dans TiamaT ni dans Label Studio.
    suppression_ls = mocker.patch.object(project_route, "delete_ls_projects")
    client.post("/suppression_projet")
    suppression_ls.assert_not_called()

# --- Gestion des images du corpus -------------------------------------------------------------------

@pytest.fixture
def corpus(espace_projets, monkeypatch):
    """Projet courant « manuscrits » avec trois images, f1.jpg annotée. Label Studio est simulé lancé."""
    from PIL import Image
    import app.services.ground_truth_service as ground_truth_service

    dossier = create_project_structure("manuscrits")
    images = dossier / "image_inputs" / "ground_truth_images"
    for nom in ["f2.jpg", "f1.jpg", "f3.tif"]:
        Image.new("RGB", (40, 30)).save(images / nom)
    (dossier / "annotations" / "ground_truth" / "1").write_text(json.dumps(
        {"id": 1, "result": [], "task": {"data": {"image": "/data/local-files/?d=projects/manuscrits/"
                                                            "image_inputs/ground_truth_images/f1.jpg"}}}))
    definir_projet_courant(espace_projets, "manuscrits")
    monkeypatch.setattr(ground_truth_service, "delete_ls_tasks", lambda projet, noms: len(noms))
    return images


def test_lien_vers_la_gestion_des_images_sous_l_envoi(client, corpus):
    page = client.get("/accueil_projet").get_data(as_text=True)
    assert 'href="/gestion_images"' in page
    # L'aperçu passe aussi par les vignettes : les .tif s'affichent
    assert "/vignettes/manuscrits/" in page
    assert 'loading="lazy"' in page


def test_pas_de_lien_sans_images(client, espace_projets):
    create_project_structure("manuscrits")
    definir_projet_courant(espace_projets, "manuscrits")
    assert 'href="/gestion_images"' not in client.get("/accueil_projet").get_data(as_text=True)


def test_page_de_gestion_affiche_toutes_les_images_triees(client, corpus):
    page = client.get("/gestion_images").get_data(as_text=True)

    positions = [page.index(f'value="{nom}"') for nom in ["f1.jpg", "f2.jpg", "f3.tif"]]
    assert positions == sorted(positions)
    assert "3 images, dont 1 annotée" in page
    assert page.count("data-annotee") == 1
    assert page.count('loading="lazy"') == 3


def test_page_de_gestion_sans_projet_courant(client, espace_projets):
    reponse = client.get("/gestion_images")
    assert reponse.status_code == 302
    assert reponse.headers["Location"] == "/"


def test_vignette_servie_en_jpeg(client, corpus):
    reponse = client.get("/vignettes/manuscrits/f3.tif")
    assert reponse.status_code == 200
    assert reponse.mimetype == "image/jpeg"


@pytest.mark.parametrize("url", [
    "/vignettes/manuscrits/absente.jpg",
    "/vignettes/manuscrits/..%2F..%2Fconfig.json",
    "/vignettes/manuscrits/.cache.jpg",
    "/vignettes/inconnu/f1.jpg",
    "/vignettes/manuscrits/manuscrits_data.csv",
])
def test_vignette_refusee(client, corpus, url):
    assert client.get(url).status_code == 404


def test_retirer_la_selection(client, corpus):
    reponse = client.post("/retirer_images", data={"projet": "manuscrits", "images": ["f1.jpg", "f3.tif"]},
                          follow_redirects=True)

    page = reponse.get_data(as_text=True)
    assert "2 images retirées du projet, avec 1 annotation." in page
    assert sorted(f.name for f in corpus.iterdir()) == ["f2.jpg"]
    assert not any((corpus.parents[1] / "annotations" / "ground_truth").iterdir())


def test_retrait_refuse_si_le_projet_courant_a_change(client, corpus, espace_projets):
    create_project_structure("incunables")
    definir_projet_courant(espace_projets, "incunables")

    reponse = client.post("/retirer_images", data={"projet": "manuscrits", "images": ["f1.jpg"]},
                          follow_redirects=True)

    assert "aucune image n&#39;a été retirée" in reponse.get_data(as_text=True)
    assert len(list(corpus.iterdir())) == 3


def test_retrait_sans_selection(client, corpus):
    reponse = client.post("/retirer_images", data={"projet": "manuscrits"}, follow_redirects=True)
    assert "Aucune image sélectionnée." in reponse.get_data(as_text=True)
    assert len(list(corpus.iterdir())) == 3


def test_retrait_avec_label_studio_ferme(client, corpus, monkeypatch):
    import app.services.ground_truth_service as ground_truth_service

    def ferme(projet, noms):
        raise RuntimeError("Label Studio n'est pas lancé")
    monkeypatch.setattr(ground_truth_service, "delete_ls_tasks", ferme)

    page = client.post("/retirer_images", data={"projet": "manuscrits", "images": ["f2.jpg"]},
                       follow_redirects=True).get_data(as_text=True)

    assert "1 image retirée du projet." in page
    assert "Label Studio n&#39;est pas ouvert" in page
    assert "prochain lancement de l&#39;annotation" in page


def test_retrait_uniquement_en_post(client, corpus):
    assert client.get("/retirer_images?projet=manuscrits&images=f1.jpg").status_code == 405
    assert len(list(corpus.iterdir())) == 3


def test_retrait_refuse_sans_jeton_csrf(app, client, corpus):
    app.config["WTF_CSRF_ENABLED"] = True
    try:
        client.post("/retirer_images", data={"projet": "manuscrits", "images": ["f1.jpg"]})
    finally:
        app.config["WTF_CSRF_ENABLED"] = False
    assert len(list(corpus.iterdir())) == 3