# Data sources

Official data, downloaded on 24 December 2026 by `tools/get_data.py`. Nothing is invented: rows are only filtered, averaged or drawn at random.

| File | Source | Period | Terms |
|---|---|---|---|
| `flights_france_monthly.csv` | Eurostat, table `avia_paoc` (passengers carried, France, all flights), updated 3 December 2026 | January 2002 to April 2026 | reuse allowed, cite Eurostat |
| `electricity_france_daily.csv` | Consumption: RTE, *Consommation quotidienne brute*. Temperature: *Température quotidienne régionale*, plain average of 13 regions. Both on ODRÉ (odre.opendatasoft.com). 37 days are missing at the source or incomplete | 1 January 2016 to 31 October 2026 | Licence Ouverte 2.0 |
| `jobs_france_2023.csv.gz`, `jobs_france_pairs.csv` | INSEE, *Description des emplois salariés en 2023*, detail file `FD_SALAAN` (insee.fr/fr/statistiques/8730395). 60,000 random records, full time and all year | 2023 | reuse allowed, cite INSEE |
| `home_sales_france_2025.csv.gz`, `home_towns_france.csv` | DGFiP, *Demandes de valeurs foncières*, version of Etalab (files.data.gouv.fr/geo-dvf). 100,000 random sales of one single home, without address; and the usual price of 2024 for 4,547 towns. Without Alsace, Moselle and Mayotte, which are not in DVF | 2024 and 2025 | Licence Ouverte 2.0; it is forbidden to use these data to identify people |

Other files

| File | Source | Terms |
|---|---|---|
| `ames_housing.csv.gz` | Ames Housing, D. De Cock, *Journal of Statistics Education* 19(3), 2011 | published for teaching use, cite the paper |
| `bike_sharing_hour.csv.gz` | UCI Bike Sharing (Fanaee-T & Gama, 2013) | CC BY 4.0 |
| `unemployment_france_monthly.csv` | OECD harmonised unemployment rate, France, via FRED series LRHUTTTTFRM156S | cite OECD / FRED |
| `unemployment_drivers_france.csv` | Eurostat (une_rt_m, ei_bsco_m, ei_bsse_m_r2, ei_bsbu_m_r2, ei_bssi_m_r2, namq_10_gdp) and INSEE (series 001565530, 001796629, 001577293, 010598384), downloaded December 2026 | reuse allowed, cite Eurostat and INSEE |
| `unemployment_worldbank_yearly.csv` | World Bank indicator SL.UEM.TOTL.ZS (ILO estimate) | CC BY 4.0 |
| `titanic.csv` | Passenger list of 1912, version of the Kaggle competition *Titanic* | historical list, no explicit licence |
| `dry_bean.csv.gz` | UCI Dry Bean (Koklu & Ozkan, 2020) | CC BY 4.0 |
| `superstore.csv` | Tableau, *Sample Superstore* (invented company) | sample file for practice, no explicit licence |
| `penguins.csv` | palmerpenguins (Horst, Hill & Gorman) | CC0 |
| `sms_spam.csv.gz` | UCI SMS Spam Collection (Almeida & Hidalgo, 2011) | CC BY 4.0 |
| `sentiment_sentences.csv.gz` | UCI Sentiment Labelled Sentences (Kotzias et al., 2015) | CC BY 4.0 |

Downloaded when a notebook runs, not stored here: UCI Human Activity Recognition (CC BY 4.0), Penn-Fudan Pedestrians, WikiANN, SQuAD, and the pretrained models named in each notebook.
