/* Plain-language texts of the simple mode. [English, French] everywhere. */
const HOODS = { NAmes: "North Ames", CollgCr: "College Creek", OldTown: "Old Town", Edwards: "Edwards", Somerst: "Somerset", NridgHt: "Northridge Heights", Gilbert: "Gilbert", Sawyer: "Sawyer", NWAmes: "Northwest Ames", SawyerW: "Sawyer West", Mitchel: "Mitchell", BrkSide: "Brookside", Crawfor: "Crawford", IDOTRR: "Iowa DOT and Rail Road", Timber: "Timberland", NoRidge: "Northridge", StoneBr: "Stone Brook", SWISU: "South and West of ISU", ClearCr: "Clear Creek", MeadowV: "Meadow Village", BrDale: "Briardale", Blmngtn: "Bloomington Heights" };
const same = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, [v, v]]));
const M2 = { k: 10.764 };   // the French page asks for square metres, the model wants square feet

const SIMPLE = {
  ames_prices: {
    icon: "house", q: ["How much is this house worth?", "Combien vaut cette maison ?"],
    d: ["Describe a house in ten answers. The model learned from 2,300 real sales in Ames, a town in Iowa, between 2006 and 2010.", "Décrivez une maison en dix réponses. Le modèle a appris de 2 300 vraies ventes à Ames, une ville de l'Iowa, entre 2006 et 2010."],
    many: ["houses", "maisons"], value: ["price", "prix"],
    f: { "Overall Qual": ["Quality of the house, from 1 (poor) to 10 (excellent)", "Qualité de la maison, de 1 (mauvaise) à 10 (excellente)"], "Gr Liv Area": ["Living area (square feet)", "Surface habitable (m²)", M2], "Total Bsmt SF": ["Basement area (square feet)", "Surface du sous-sol (m²)", M2], "Garage Cars": ["Cars that fit in the garage", "Voitures dans le garage"], "Full Bath": ["Bathrooms", "Salles de bain"], "Year Built": ["Year it was built", "Année de construction"], "Year Remod/Add": ["Year of the last renovation", "Année de la dernière rénovation"], "Lot Area": ["Land area (square feet)", "Surface du terrain (m²)", M2], Fireplaces: ["Fireplaces", "Cheminées"], Neighborhood: ["Neighbourhood", "Quartier"] },
    o: { Neighborhood: same(HOODS) },
  },
  sms_spam: {
    icon: "message", q: ["Is this message a scam or spam?", "Ce message est-il un spam ?"],
    d: ["Paste a text message in English. The model learned from 4,000 real messages, and it would rather let a spam through than block a friend.", "Collez un SMS en anglais. Le modèle a appris de 4 000 vrais messages, et il préfère laisser passer un spam plutôt que bloquer un ami."],
    many: ["messages", "messages"], yes: ["spam", "spam"], no: ["normal messages", "messages normaux"],
    ans: [["This looks like a normal message", "Ce message semble normal"], ["This looks like spam", "Ce message ressemble à un spam"]],
    similar: ["Of the {n} test messages that got a similar score, {k} really were spam.", "Sur les {n} messages de test avec un score proche, {k} étaient vraiment du spam."],
  },
  mnist_mlp: {
    icon: "draw", q: ["Can a computer read your handwriting?", "Un ordinateur peut-il lire votre écriture ?"],
    d: ["Draw a digit with your mouse or your finger. The model learned from 60,000 handwritten digits.", "Dessinez un chiffre à la souris ou au doigt. Le modèle a appris de 60 000 chiffres écrits à la main."], many: ["digits", "chiffres"], one: ["This is a {x}", "C'est un {x}"],
  },
  airpassengers_sarima: {
    icon: "forecast", q: ["How many people will take the plane?", "Combien de personnes prendront l'avion ?"],
    d: ["Airlines plan ahead. The model learned the rhythm of 1949 to 1958, then had to guess 1959 and 1960.", "Les compagnies prévoient à l'avance. Le modèle a appris le rythme de 1949 à 1958, puis a dû deviner 1959 et 1960."], many: ["months", "mois"],
  },
  titanic_logreg: {
    icon: "ship", q: ["Would this passenger have survived the Titanic?", "Ce passager aurait-il survécu au Titanic ?"],
    d: ["Describe a passenger. The model learned from 712 real passengers.", "Décrivez un passager. Le modèle a appris de 712 vrais passagers."],
    many: ["passengers", "passagers"], yes: ["survived", "survivants"], no: ["died", "décédés"],
    ans: [["This passenger would probably not have survived", "Ce passager n'aurait probablement pas survécu"], ["This passenger would probably have survived", "Ce passager aurait probablement survécu"]],
    similar: ["Of the {n} test passengers with a similar score, {k} really survived.", "Sur les {n} passagers de test avec un score proche, {k} ont vraiment survécu."],
    f: { Pclass: ["Ticket class", "Classe du billet"], Sex: ["Sex", "Sexe"], Age: ["Age", "Âge"], SibSp: ["Brothers, sisters or spouse on board", "Frères, sœurs ou conjoint à bord"], Parch: ["Parents or children on board", "Parents ou enfants à bord"], Fare: ["Price of the ticket (pounds of 1912)", "Prix du billet (livres de 1912)"], Embarked: ["Boarded at", "Embarqué à"] },
    o: { Pclass: { 1: ["1st class", "1re classe"], 2: ["2nd class", "2e classe"], 3: ["3rd class", "3e classe"] }, Sex: { male: ["Man", "Homme"], female: ["Woman", "Femme"] }, Embarked: { S: ["Southampton (England)", "Southampton (Angleterre)"], C: ["Cherbourg (France)", "Cherbourg (France)"], Q: ["Queenstown (Ireland)", "Queenstown (Irlande)"] } },
  },
  cifar10_cnn: {
    icon: "image", q: ["What is in this photo?", "Qu'y a-t-il sur cette photo ?"],
    d: ["Send a photo of an animal or a vehicle. This small model only knows ten things and sees tiny pictures, so it is often wrong.", "Envoyez une photo d'animal ou de véhicule. Ce petit modèle ne connaît que dix choses et voit des images minuscules : il se trompe souvent."], many: ["photos", "photos"], one: ["I see: {x}", "Je vois : {x}"],
    names: { airplane: ["plane", "avion"], automobile: ["car", "voiture"], bird: ["bird", "oiseau"], cat: ["cat", "chat"], deer: ["deer", "cerf"], dog: ["dog", "chien"], frog: ["frog", "grenouille"], horse: ["horse", "cheval"], ship: ["ship", "bateau"], truck: ["truck", "camion"] },
  },
  drybean_classifier: {
    icon: "bean", q: ["Which kind of bean is this?", "De quelle variété est ce haricot ?"],
    d: ["A camera measured 13,600 beans. Pick one the model has never seen and check its answer against the truth.", "Une caméra a mesuré 13 600 haricots. Prenez-en un que le modèle n'a jamais vu et comparez sa réponse à la vérité."], many: ["beans", "haricots"], one: ["It says: {x}", "Il répond : {x}"],
    names: same({ BARBUNYA: "Barbunya", BOMBAY: "Bombay", CALI: "Cali", DERMASON: "Dermason", HOROZ: "Horoz", SEKER: "Seker", SIRA: "Sira" }),
  },
  startups_linreg: {
    icon: "chart", q: ["How much profit could this company make?", "Quel bénéfice cette entreprise pourrait-elle faire ?"],
    d: ["Say how much a company spends. The model learned from only 40 companies, so take it with care.", "Indiquez les dépenses d'une entreprise. Le modèle n'a appris que de 40 entreprises : à prendre avec prudence."],
    many: ["companies", "entreprises"], value: ["profit", "bénéfice"],
    f: { "R&D Spend": ["Spent on research ($)", "Dépenses en recherche ($)"], Administration: ["Spent on administration ($)", "Dépenses d'administration ($)"], "Marketing Spend": ["Spent on marketing ($)", "Dépenses en marketing ($)"], State: ["State", "État"] },
    o: { State: { California: ["California", "Californie"], Florida: ["Florida", "Floride"], "New York": ["New York", "New York"] } },
  },
  adult_income_gb: {
    icon: "work", q: ["Did this person earn more than $50,000 a year in 1994?", "Cette personne gagnait-elle plus de 50 000 $ par an en 1994 ?"],
    d: ["Built on the 1994 census of the United States.", "Construit sur le recensement américain de 1994."],
    warn: ["This model learned from data full of the inequalities of its time: changing only the sex or the origin can change the answer. It is here to show that risk. Never use such a model to decide about real people.", "Ce modèle a appris de données marquées par les inégalités de leur époque : changer seulement le sexe ou l'origine peut changer la réponse. Il est là pour montrer ce risque. N'utilisez jamais un tel modèle pour décider du sort de vraies personnes."],
    many: ["people", "personnes"], yes: ["more than $50,000", "plus de 50 000 $"], no: ["$50,000 or less", "50 000 $ ou moins"],
    ans: [["Probably $50,000 or less", "Probablement 50 000 $ ou moins"], ["Probably more than $50,000", "Probablement plus de 50 000 $"]],
    similar: ["Of the {n} test people with a similar score, {k} really earned more than $50,000.", "Sur les {n} personnes de test avec un score proche, {k} gagnaient vraiment plus de 50 000 $."],
    f: { age: ["Age", "Âge"], workclass: ["Employer", "Employeur"], education_num: ["Education level (9 = high school, 13 = bachelor)", "Niveau d'études (9 = bac, 13 = licence)"], marital_status: ["Family situation", "Situation familiale"], occupation: ["Job", "Métier"], relationship: ["Place in the household", "Place dans le foyer"], race: ["Origin (called “race” in the 1994 census)", "Origine (« race » dans le recensement de 1994)"], sex: ["Sex", "Sexe"], capital_gain: ["Gains from investments ($)", "Gains de placements ($)"], capital_loss: ["Losses from investments ($)", "Pertes de placements ($)"], hours_per_week: ["Hours of work per week", "Heures de travail par semaine"], native_country: ["Country of birth", "Pays de naissance"] },
    o: {
      workclass: { Private: ["Private company", "Entreprise privée"], "Self-emp-not-inc": ["Self-employed", "Indépendant"], "Self-emp-inc": ["Own company", "Sa propre société"], "Federal-gov": ["Federal state", "État fédéral"], "Local-gov": ["Local government", "Collectivité locale"], "State-gov": ["State government", "Gouvernement d'un État"], "Without-pay": ["Unpaid", "Sans salaire"], "Never-worked": ["Never worked", "N'a jamais travaillé"] },
      marital_status: { "Married-civ-spouse": ["Married", "Marié(e)"], "Never-married": ["Never married", "Jamais marié(e)"], Divorced: ["Divorced", "Divorcé(e)"], Separated: ["Separated", "Séparé(e)"], Widowed: ["Widowed", "Veuf ou veuve"], "Married-spouse-absent": ["Married, spouse absent", "Marié(e), conjoint absent"], "Married-AF-spouse": ["Married to a soldier", "Marié(e) à un militaire"] },
      occupation: { "Prof-specialty": ["Specialist (doctor, teacher, engineer)", "Spécialiste (médecin, professeur, ingénieur)"], "Exec-managerial": ["Manager", "Cadre dirigeant"], "Craft-repair": ["Craft and repair", "Artisanat et réparation"], "Adm-clerical": ["Office work", "Travail de bureau"], Sales: ["Sales", "Vente"], "Other-service": ["Other services", "Autres services"], "Machine-op-inspct": ["Machine operator", "Opérateur de machine"], "Transport-moving": ["Transport", "Transport"], "Handlers-cleaners": ["Handling and cleaning", "Manutention et nettoyage"], "Farming-fishing": ["Farming and fishing", "Agriculture et pêche"], "Tech-support": ["Technical support", "Support technique"], "Protective-serv": ["Security", "Sécurité"], "Priv-house-serv": ["Work in private homes", "Service à domicile"], "Armed-Forces": ["Army", "Armée"] },
      relationship: { Husband: ["Husband", "Mari"], Wife: ["Wife", "Épouse"], "Own-child": ["Child", "Enfant"], Unmarried: ["Not married, with family", "Non marié(e), avec famille"], "Not-in-family": ["Lives without family", "Vit sans famille"], "Other-relative": ["Other relative", "Autre parent"] },
      race: { White: ["White", "Blanc"], Black: ["Black", "Noir"], "Asian-Pac-Islander": ["Asian or Pacific", "Asie ou Pacifique"], "Amer-Indian-Eskimo": ["Native American", "Amérindien"], Other: ["Other", "Autre"] }, sex: { Male: ["Man", "Homme"], Female: ["Woman", "Femme"] },
      native_country: { "United-States": ["United States", "États-Unis"], Mexico: ["Mexico", "Mexique"], Philippines: ["Philippines", "Philippines"], Germany: ["Germany", "Allemagne"], Canada: ["Canada", "Canada"], India: ["India", "Inde"], England: ["England", "Angleterre"], Cuba: ["Cuba", "Cuba"], Jamaica: ["Jamaica", "Jamaïque"], "Puerto-Rico": ["Puerto Rico", "Porto Rico"], "El-Salvador": ["El Salvador", "Salvador"], South: ["“South” (unclear in the source)", "« South » (peu clair dans la source)"] },
    },
  },
  unemployment: {
    icon: "chart", q: ["Can we predict unemployment?", "Peut-on prévoir le chômage ?"],
    d: ["An experiment with an honest answer: hiring plans, growth and household fears against a very simple guess.", "Une expérience avec une réponse honnête : projets d'embauche, croissance et craintes des ménages contre une devinette très simple."], many: ["forecasts", "prévisions"], experiment: true, notebook: "13_unemployment_forecasting.ipynb",
  },
};
