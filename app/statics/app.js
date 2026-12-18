/* Affiche le nom du projet courant dans l'en-tête. Le nom est gardé en sessionStorage,
   car toutes les routes ne le transmettent pas au template. */
(function () {
  var CLE = 'tiamat.projet';
  var pastille = document.querySelector('[data-projet]');
  if (!pastille) return;

  var nom = pastille.getAttribute('data-projet');
  try {
    if (nom) sessionStorage.setItem(CLE, nom);
    else nom = sessionStorage.getItem(CLE) || '';
  } catch (e) {
    nom = nom || '';
  }
  if (!nom) return;

  pastille.querySelector('[data-projet-nom]').textContent = nom;
  pastille.hidden = false;
})();

/* Traitements longs : un bouton ou lien avec data-attente affiche le libellé d'attente
   et ne peut être déclenché qu'une fois. */
(function () {
  function marquer(el) {
    if (el.getAttribute('aria-busy') === 'true') return;
    el.dataset.libelleOrigine = el.textContent;
    el.textContent = el.dataset.attente;
    el.setAttribute('aria-busy', 'true');
  }
  document.addEventListener('click', function (e) {
    var lien = e.target.closest('a[data-attente]');
    if (!lien || e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey) return;
    if (lien.getAttribute('aria-busy') === 'true') { e.preventDefault(); return; }
    marquer(lien);
  });
  document.addEventListener('submit', function (e) {
    var bouton = e.target.querySelector('button[data-attente]');
    if (!bouton) return;
    marquer(bouton);
    setTimeout(function () { bouton.disabled = true; }, 0);
  });
  window.addEventListener('pageshow', function (e) {
    if (!e.persisted) return;
    document.querySelectorAll('[aria-busy="true"]').forEach(function (el) {
      el.textContent = el.dataset.libelleOrigine;
      el.removeAttribute('aria-busy');
      el.disabled = false;
    });
  });
})();

/* Formulaires d'envoi d'images : affiche le nombre d'images choisies et leurs noms. */
(function () {
  document.querySelectorAll('form[data-envoi]').forEach(function (form) {
    var champ = form.querySelector('input[type="file"]');
    var etat = form.querySelector('[data-selection]');
    var liste = form.querySelector('[data-liste]');
    if (!champ || !etat || !liste) return;
    champ.addEventListener('change', function () {
      var n = champ.files.length;
      etat.textContent = n === 0 ? 'Aucune image choisie' : n + (n === 1 ? ' image choisie' : ' images choisies');
      liste.textContent = '';
      Array.prototype.forEach.call(champ.files, function (fichier) {
        var li = document.createElement('li');
        li.textContent = fichier.name;
        li.title = fichier.name;
        liste.appendChild(li);
      });
      liste.hidden = n === 0;
    });
  });
})();

/* Jeton CSRF : /accueil_projet n'accepte que des envois avec un jeton valide, qui peut expirer
   sur une page ouverte depuis longtemps. Le jeton est relu sur la page d'accueil. */
(function () {
  function jetonFrais() {
    return fetch('/', { credentials: 'same-origin' })
      .then(function (r) { return r.text(); })
      .then(function (html) {
        var jeton = new DOMParser().parseFromString(html, 'text/html').querySelector('input[name="csrf_token"]');
        if (!jeton) throw new Error('jeton introuvable');
        return jeton.value;
      });
  }

  /* Bouton « retour au corpus » : envoie le formulaire avec un jeton frais. */
  document.querySelectorAll('form[data-csrf-auto]').forEach(function (form) {
    var champ = form.querySelector('input[name="csrf_token"]');
    form.addEventListener('submit', function (e) {
      if (champ.value) return;
      e.preventDefault();
      jetonFrais()
        .then(function (jeton) { champ.value = jeton; form.submit(); })
        .catch(function () { window.location.href = '/#projets'; });
    });
  });

  /* Après un envoi, la route ne transmet pas le total du projet : il est relu sur la page
     Corpus en arrière-plan (attribut data-total). En cas d'échec, rien n'est ajouté. */
  var cible = document.querySelector('[data-total-projet]');
  if (!cible) return;
  jetonFrais()
    .then(function (jeton) {
      var corps = new URLSearchParams({ csrf_token: jeton, nom: '', projet_existant: cible.getAttribute('data-projet') });
      return fetch('/accueil_projet', { method: 'POST', body: corps, credentials: 'same-origin' });
    })
    .then(function (r) { return r.text(); })
    .then(function (html) {
      var section = new DOMParser().parseFromString(html, 'text/html').querySelector('[data-total]');
      var total = section ? parseInt(section.getAttribute('data-total'), 10) : 0;
      if (!total) return;
      cible.textContent = ' Le projet contient maintenant ' + total + (total === 1 ? ' image.' : ' images.');
      var galerie = document.querySelector('[data-total-galerie]');
      if (galerie && total > parseInt(galerie.getAttribute('data-affiche'), 10)) galerie.textContent = ' sur ' + total;
    })
    .catch(function () {});
})();

/* Sondage (page de lancement de Label Studio) : interroge l'URL indiquée à intervalle
   régulier, et suit la redirection dès qu'elle a lieu. */
(function () {
  var zone = document.querySelector('[data-sondage]');
  if (!zone) return;
  var url = zone.getAttribute('data-sondage');
  var delai = parseInt(zone.getAttribute('data-sondage-delai'), 10) || 2000;
  var minuteur = setInterval(function () {
    fetch(url).then(function (r) {
      if (r.redirected) { clearInterval(minuteur); window.location.href = r.url; }
    }).catch(function () {});
  }, delai);
})();

/* Boîte de confirmation : un bouton avec data-ouvrir-dialogue ouvre la balise dialog dont l'id
   est indiqué ; un élément avec data-fermer la referme. */
(function () {
  document.querySelectorAll('[data-ouvrir-dialogue]').forEach(function (bouton) {
    var dialogue = document.getElementById(bouton.getAttribute('data-ouvrir-dialogue'));
    if (!dialogue || !dialogue.showModal) return;
    bouton.addEventListener('click', function () { dialogue.showModal(); });
    dialogue.querySelectorAll('[data-fermer]').forEach(function (el) {
      el.addEventListener('click', function () { dialogue.close(); });
    });
  });
})();

/* Retrait d'images (page de gestion des images) : la croix d'une vignette coche une case
   (envoyée par le formulaire data-retrait). Ce script tient le compte, active le bouton
   « Retirer la sélection », permet de sélectionner une plage avec Maj + clic, et remplit
   l'avertissement avant l'envoi. */
(function () {
  var form = document.querySelector('form[data-retrait]');
  if (!form) return;
  var cases = Array.prototype.slice.call(document.querySelectorAll('input[name="images"][form="' + form.id + '"]'));
  var compte = form.querySelector('[data-compte]');
  var ouvrir = form.querySelector('[data-ouvrir-retrait]');
  var toutEnlever = form.querySelector('[data-tout-deselectionner]');
  var dialogue = form.querySelector('dialog');
  var derniere = null;

  function cochees() { return cases.filter(function (c) { return c.checked; }); }
  function pluriel(n, mot) { return n + ' ' + mot + (n > 1 ? 's' : ''); }

  function majCompte() {
    var n = cochees().length;
    compte.textContent = n === 0 ? 'Aucune image sélectionnée' : pluriel(n, 'image') + ' sélectionnée' + (n > 1 ? 's' : '');
    ouvrir.disabled = n === 0;
    toutEnlever.hidden = n === 0;
  }

  cases.forEach(function (c) {
    c.addEventListener('change', majCompte);
  });

  /* Maj + clic : sans cela, le navigateur sélectionnerait aussi le texte entre les deux croix. */
  document.addEventListener('mousedown', function (e) {
    if (e.shiftKey && e.target.closest('.vignette__croix')) e.preventDefault();
  });

  /* Maj + clic sur une croix : toute la plage depuis la précédente prend le même état. */
  document.addEventListener('click', function (e) {
    var croix = e.target.closest('.vignette__croix');
    if (!croix) return;
    var c = document.getElementById(croix.getAttribute('for'));
    var i = cases.indexOf(c);
    if (i < 0) return;
    if (e.shiftKey && derniere !== null && derniere !== i) {
      e.preventDefault();
      var etat = !c.checked;
      var debut = Math.min(derniere, i), fin = Math.max(derniere, i);
      for (var k = debut; k <= fin; k++) cases[k].checked = etat;
      majCompte();
    }
    derniere = i;
  });

  toutEnlever.addEventListener('click', function () {
    cases.forEach(function (c) { c.checked = false; });
    derniere = null;
    majCompte();
  });

  ouvrir.addEventListener('click', function () {
    var selection = cochees();
    if (!selection.length) return;
    var n = selection.length;
    form.querySelector('[data-titre-retrait]').textContent = 'Retirer ' + (n === 1 ? 'cette image' : 'ces ' + n + ' images') + ' ?';

    var liste = form.querySelector('[data-liste-retrait]');
    liste.textContent = '';
    var annotees = 0;
    selection.forEach(function (c) {
      var li = document.createElement('li');
      li.textContent = c.value;
      li.title = c.value;
      liste.appendChild(li);
      if (c.closest('.vignette').hasAttribute('data-annotee')) annotees++;
    });

    var alerte = form.querySelector('[data-alerte-annotees]');
    alerte.hidden = annotees === 0;
    alerte.textContent = annotees === 0 ? '' : (annotees === n
      ? (n === 1 ? 'Cette image est annotée : son annotation sera perdue.' : 'Ces images sont annotées : leurs annotations seront perdues.')
      : pluriel(annotees, 'image') + ' sur ' + n + (annotees > 1 ? ' sont annotées' : ' est annotée') + ' : ' + (annotees > 1 ? 'leurs annotations seront perdues.' : 'son annotation sera perdue.'));
    dialogue.showModal();
  });

  dialogue.querySelectorAll('[data-fermer]').forEach(function (el) {
    el.addEventListener('click', function () { dialogue.close(); });
  });

  /* Retour arrière : le navigateur peut restaurer les cases cochées sans déclencher « change ». */
  window.addEventListener('pageshow', majCompte);
  majCompte();
})();