/* Plain-language texts of the simple mode. [English, French] everywhere. */
const MONTHS = { Jan: ["January", "Janvier"], Feb: ["February", "Février"], Mar: ["March", "Mars"], Apr: ["April", "Avril"], May: ["May", "Mai"], Jun: ["June", "Juin"], Jul: ["July", "Juillet"], Aug: ["August", "Août"], Sep: ["September", "Septembre"], Oct: ["October", "Octobre"], Nov: ["November", "Novembre"], Dec: ["December", "Décembre"] };
const same = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, [v, v]]));

const SIMPLE = {
  home_prices: {
    icon: "house", q: ["What is this home worth in France?", "Combien vaut ce logement en France ?"],
    d: ["Give the town, the area and the rooms. The model learned from 80,000 real sales of 2025, published by the French tax office.", "Donnez la ville, la surface et les pièces. Le modèle a appris de 80 000 vraies ventes de 2025, publiées par les impôts (DGFiP)."],
    note: ["It does not see the state of the home, the floor, the view or the energy grade. It is an order of size, not an official estimate.", "Il ne voit ni l'état du logement, ni l'étage, ni la vue, ni le DPE. C'est un ordre de grandeur, pas une estimation officielle."],
    many: ["sales", "ventes"], value: ["price", "prix"], base: ["Multiplying the area by the usual price of the town would be within {a}% half of the time.", "Multiplier la surface par le prix habituel de la ville donnerait la moitié des réponses à moins de {a} %."],
    f: { town: ["Town", "Ville"], kind: ["Kind of home", "Type de logement"], living_area: ["Living area (m²)", "Surface habitable (m²)"], rooms: ["Rooms (kitchen and bathroom not counted)", "Pièces (sans cuisine ni salle de bain)"], land_area: ["Land (m²)", "Terrain (m²)"] },
    o: { kind: { flat: ["Flat", "Appartement"], house: ["House", "Maison"] } },
  },
  electricity: {
    icon: "bolt", q: ["How much electricity will France use in a day?", "Combien d'électricité la France consomme-t-elle en un jour ?"],
    d: ["Choose the weather and the day. The model learned from every day between 2021 and October 2025, then was tested on the next twelve months.", "Choisissez la météo et le jour. Le modèle a appris de tous les jours entre 2021 et octobre 2025, puis a été testé sur les douze mois suivants."],
    note: ["1 GWh is one million kWh, the unit of your electricity bill. The model does not know school holidays or bridge days.", "1 GWh, c'est un million de kWh, l'unité de votre facture. Le modèle ne connaît ni les vacances scolaires ni les ponts."],
    many: ["days", "jours"], value: ["consumption", "consommation"], base: ["Taking the same weekday one year earlier would be within {a}% half of the time.", "Prendre le même jour de l'année d'avant donnerait la moitié des réponses à moins de {a} %."],
    f: { temperature: ["Average temperature in France that day (°C)", "Température moyenne en France ce jour-là (°C)"], month: ["Month", "Mois"], day: ["Kind of day", "Type de jour"] },
    o: { month: MONTHS, day: { "working day": ["Working day", "Jour ouvré"], saturday: ["Saturday", "Samedi"], "sunday or holiday": ["Sunday or public holiday", "Dimanche ou jour férié"] } },
  },
  job_pay: {
    icon: "work", q: ["Does this job pay more than €2,500 net a month?", "Ce métier paie-t-il plus de 2 500 € net par mois ?"],
    d: ["Describe a job, not a person. The model learned from 48,000 French pay records of 2023 (INSEE): full time, all year.", "Décrivez un métier, pas une personne. Le modèle a appris de 48 000 fiches de paie françaises de 2023 (Insee) : temps plein, toute l'année."],
    note: ["Age and sex are not asked: they would add 2 right answers in 100, but a job should not be judged by who does it. Do not use this to set a salary.", "L'âge et le sexe ne sont pas demandés : ils ajouteraient 2 bonnes réponses sur 100, mais un métier ne se juge pas à la personne qui l'exerce. Ne l'utilisez pas pour fixer un salaire."],
    many: ["jobs", "emplois"], yes: ["more than €2,500", "plus de 2 500 €"], no: ["€2,500 or less", "2 500 € ou moins"],
    ans: [["Probably €2,500 or less", "Probablement 2 500 € ou moins"], ["Probably more than €2,500", "Probablement plus de 2 500 €"]],
    similar: ["Of the {n} test jobs with a similar score, {k} really paid more than €2,500.", "Sur les {n} emplois de test avec un score proche, {k} payaient vraiment plus de 2 500 €."],
    f: { job: ["Job", "Métier"], sector: ["Sector", "Secteur"], region: ["Region", "Région"], size: ["People at the workplace", "Personnes sur le lieu de travail"], contract: ["Contract", "Contrat"] },
    o: {
      job: { 38: ["Engineer or technical manager", "Ingénieur ou cadre technique"], 37: ["Office or sales manager", "Cadre administratif ou commercial"], 33: ["Senior civil servant", "Cadre de la fonction publique"], 34: ["Teacher (secondary, university), scientist", "Professeur (collège, lycée, université), scientifique"], 35: ["Journalist, artist, media", "Journaliste, artiste, média"], 42: ["Primary school teacher", "Professeur des écoles"], 43: ["Nurse, health or social worker", "Infirmier, santé ou travail social"], 45: ["Mid-level civil servant", "Profession intermédiaire de la fonction publique"], 46: ["Mid-level office or sales job", "Profession intermédiaire du commerce ou de l'administratif"], 47: ["Technician", "Technicien"], 48: ["Foreman, supervisor", "Agent de maîtrise"], 52: ["Public service employee", "Employé de la fonction publique"], 53: ["Police, army, security guard", "Policier, militaire, agent de sécurité"], 54: ["Office employee", "Employé administratif"], 55: ["Shop employee", "Employé de commerce"], 56: ["Waiter, hairdresser, home help", "Serveur, coiffeur, aide à domicile"], 62: ["Skilled factory worker", "Ouvrier qualifié de l'industrie"], 63: ["Skilled craft worker (builder, cook…)", "Ouvrier qualifié artisanal (bâtiment, cuisine…)"], 64: ["Driver", "Chauffeur"], 65: ["Skilled warehouse or transport worker", "Ouvrier qualifié du magasinage ou du transport"], 67: ["Unskilled factory worker", "Ouvrier non qualifié de l'industrie"], 68: ["Unskilled craft worker, cleaner", "Ouvrier non qualifié artisanal, nettoyage"], 69: ["Farm worker", "Ouvrier agricole"] },
      sector: { AZ: ["Farming", "Agriculture"], C1: ["Food industry", "Industrie alimentaire"], C2: ["Oil refining", "Raffinage"], C3: ["Electrical, electronic goods, machines", "Équipements électriques, électroniques, machines"], C4: ["Cars, planes, trains, boats", "Automobile, avions, trains, bateaux"], C5: ["Other industry", "Autre industrie"], DE: ["Energy, water, waste", "Énergie, eau, déchets"], FZ: ["Construction", "Construction"], GZ: ["Shops, wholesale, garages", "Commerce, garages"], HZ: ["Transport and storage", "Transport et entreposage"], IZ: ["Hotels and restaurants", "Hôtels et restaurants"], JZ: ["IT, telecoms, media", "Informatique, télécoms, médias"], KZ: ["Banks and insurance", "Banque et assurance"], LZ: ["Real estate", "Immobilier"], MN: ["Services to companies", "Services aux entreprises"], OQ: ["Public service, education, health", "Administration, enseignement, santé"], RU: ["Other services, culture, sport", "Autres services, culture, sport"] },
      region: same({ 11: "Île-de-France", 24: "Centre-Val de Loire", 27: "Bourgogne-Franche-Comté", 28: "Normandie", 32: "Hauts-de-France", 44: "Grand Est", 52: "Pays de la Loire", 53: "Bretagne", 75: "Nouvelle-Aquitaine", 76: "Occitanie", 84: "Auvergne-Rhône-Alpes", 93: "Provence-Alpes-Côte d'Azur", 94: "Corse", "01": "Guadeloupe", "02": "Martinique", "03": "Guyane", "04": "La Réunion" }),
      size: { "1-9": ["1 to 9", "1 à 9"], "10-19": ["10 to 19", "10 à 19"], "20-49": ["20 to 49", "20 à 49"], "50-99": ["50 to 99", "50 à 99"], "100-249": ["100 to 249", "100 à 249"], "250+": ["250 or more", "250 ou plus"] },
      contract: { permanent: ["Permanent (CDI)", "CDI"], "fixed-term": ["Fixed-term (CDD)", "CDD"], "civil servant": ["Civil servant", "Fonctionnaire"] },
    },
  },
  flights_sarima: {
    icon: "forecast", q: ["How many people will take the plane in France?", "Combien de personnes prendront l'avion en France ?"],
    d: ["Every flight to, from and inside France, month by month, from 2002 to April 2026 (Eurostat).", "Tous les vols vers, depuis et dans la France, mois par mois, de 2002 à avril 2026 (Eurostat)."],
    note: ["COVID: in April 2020, flights fell by 99%. These months (March 2020 to December 2022) were hidden from the model, otherwise its errors were almost five times larger.", "COVID : en avril 2020, les vols ont chuté de 99 %. Ces mois (mars 2020 à décembre 2022) ont été cachés au modèle, sinon ses erreurs étaient presque cinq fois plus grandes."], many: ["months", "mois"],
  },
  sms_spam: {
    icon: "message", q: ["Is this message a scam or spam?", "Ce message est-il un spam ?"],
    d: ["Paste a text message in English. The model learned from 4,000 real messages of the 2000s: scams have changed since. It would rather let a spam through than block a friend.", "Collez un SMS en anglais. Le modèle a appris de 4 000 vrais messages des années 2000 : les arnaques ont changé depuis. Il préfère laisser passer un spam plutôt que bloquer un ami."],
    many: ["messages", "messages"], yes: ["spam", "spam"], no: ["normal messages", "messages normaux"],
    ans: [["This looks like a normal message", "Ce message semble normal"], ["This looks like spam", "Ce message ressemble à un spam"]],
    similar: ["Of the {n} test messages that got a similar score, {k} really were spam.", "Sur les {n} messages de test avec un score proche, {k} étaient vraiment du spam."],
  },
  mnist_mlp: {
    icon: "draw", q: ["Can a computer read your handwriting?", "Un ordinateur peut-il lire votre écriture ?"],
    d: ["Draw a digit with your mouse or your finger. The model learned from 60,000 digits written by hand in the 1990s.", "Dessinez un chiffre à la souris ou au doigt. Le modèle a appris de 60 000 chiffres écrits à la main dans les années 1990."], many: ["digits", "chiffres"], one: ["This is a {x}", "C'est un {x}"],
  },
  titanic_logreg: {
    icon: "ship", q: ["Would this passenger have survived the Titanic?", "Ce passager aurait-il survécu au Titanic ?"],
    d: ["Describe a passenger. The model learned from 712 real passengers of April 1912.", "Décrivez un passager. Le modèle a appris de 712 vrais passagers d'avril 1912."],
    many: ["passengers", "passagers"], yes: ["survived", "survivants"], no: ["died", "décédés"],
    ans: [["This passenger would probably not have survived", "Ce passager n'aurait probablement pas survécu"], ["This passenger would probably have survived", "Ce passager aurait probablement survécu"]],
    similar: ["Of the {n} test passengers with a similar score, {k} really survived.", "Sur les {n} passagers de test avec un score proche, {k} ont vraiment survécu."],
    f: { Pclass: ["Ticket class", "Classe du billet"], Sex: ["Man or woman", "Homme ou femme"], Age: ["Age", "Âge"], SibSp: ["Brothers, sisters or spouse on board", "Frères, sœurs ou conjoint à bord"], Parch: ["Parents or children on board", "Parents ou enfants à bord"], Fare: ["Price of the ticket (pounds of 1912)", "Prix du billet (livres de 1912)"], Embarked: ["Boarded at", "Embarqué à"] },
    o: { Pclass: { 1: ["1st class", "1re classe"], 2: ["2nd class", "2e classe"], 3: ["3rd class", "3e classe"] }, Sex: { male: ["Man", "Homme"], female: ["Woman", "Femme"] }, Embarked: { S: ["Southampton (England)", "Southampton (Angleterre)"], C: ["Cherbourg (France)", "Cherbourg (France)"], Q: ["Queenstown (Ireland)", "Queenstown (Irlande)"] } },
  },
  cifar10_cnn: {
    icon: "image", q: ["What is in this photo?", "Qu'y a-t-il sur cette photo ?"],
    d: ["Send a photo of an animal or a vehicle. This small model learned from photos of 2009, only knows ten things and sees tiny pictures, so it is often wrong.", "Envoyez une photo d'animal ou de véhicule. Ce petit modèle a appris de photos de 2009, ne connaît que dix choses et voit des images minuscules : il se trompe souvent."], many: ["photos", "photos"], one: ["I see: {x}", "Je vois : {x}"],
    names: { airplane: ["plane", "avion"], automobile: ["car", "voiture"], bird: ["bird", "oiseau"], cat: ["cat", "chat"], deer: ["deer", "cerf"], dog: ["dog", "chien"], frog: ["frog", "grenouille"], horse: ["horse", "cheval"], ship: ["ship", "bateau"], truck: ["truck", "camion"] },
  },
  drybean_classifier: {
    icon: "bean", q: ["Which kind of bean is this?", "De quelle variété est ce haricot ?"],
    d: ["A camera measured 13,600 beans (Turkish varieties, study of 2020). Pick one the model has never seen and check its answer against the truth.", "Une caméra a mesuré 13 600 haricots (variétés turques, étude de 2020). Prenez-en un que le modèle n'a jamais vu et comparez sa réponse à la vérité."], many: ["beans", "haricots"], one: ["It says: {x}", "Il répond : {x}"],
    names: same({ BARBUNYA: "Barbunya", BOMBAY: "Bombay", CALI: "Cali", DERMASON: "Dermason", HOROZ: "Horoz", SEKER: "Seker", SIRA: "Sira" }),
  },
  unemployment: {
    icon: "chart", q: ["Can we predict unemployment?", "Peut-on prévoir le chômage ?"],
    d: ["An experiment with an honest answer: hiring plans, growth and household fears against a very simple guess. France, 2005 to 2026.", "Une expérience avec une réponse honnête : projets d'embauche, croissance et craintes des ménages contre une devinette très simple. France, 2005 à 2026."], many: ["forecasts", "prévisions"], experiment: true, notebook: "13_unemployment_forecasting.ipynb",
  },
};
