# Licence notes

- 2026-11-20 - source `journal_articles` ("Journal and articles", Tier 2): licence flag set to true by the project owner.
  First article: Kalra S et al., "Prevention and Treatment of Vitamin D Deficiency in India: An Expert Group Consensus",
  Indian J Endocrinol Metab 2025;29(1), PMC11964374, https://pmc.ncbi.nlm.nih.gov/articles/PMC11964374/.
  The article page states "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 License" (copyright 2025 Indian Journal of
  Endocrinology and Metabolism). NON-COMMERCIAL ONLY; ShareAlike applies to adaptations. Retrieved with one request, PMC robots.txt
  allows /articles/. Only cut-offs, units, interpretation and one toxicity threshold are stored (see
  data/raw/journal_articles/_ingest_rules.json); dosing and treatment regimens are deliberately excluded.
  Re-check the licence before any commercial use, and add a dated line here for every further article added to this source.

- 2026-11-20 - source `icmr` (Tier 1, licence already reviewed): 15 documents added from icmr.gov.in and nin.res.in to broaden Tier 1 beyond the
  Dietary Guidelines: ICMR-NIN Dietary Guidelines booklet (2025) and RDA/EAR 2020 note; ICMR Type 1 and Type 2 diabetes guidelines;
  Treatment Guidelines for Antimicrobial Use in Common Syndromes (2019); celiac disease, rickettsial diseases (2015) and INOSA (2014) guidelines;
  and Standard Treatment Workflows for hypertension, UTI, chronic kidney disease, antenatal care, heavy menstrual bleeding, heart failure
  and stable angina. Fetched with one request per file, generic user agent, 2 s apart.
  Clinician-facing treatment documents were ingested with a dosing filter (scripts/ingest_docs.py --dose-filter: chunks with 3+ dosing tokens
  dropped; a heuristic, single dose mentions in prose can remain). NOT ingested (moved to data/raw/icmr/_excluded/): three image-only NIN leaflets
  and a text Anaemia booklet (all 2006-07: outdated NFHS-3 figures; OCR slip "within % hour"), the National Essential Diagnostics List
  (equipment/test lists, noisy), and the ICMR hypothyroidism STW (flowchart layout the parser mangles).

- 2026-11-20 - Project owner's decision: ASHAA is a non-commercial portfolio demo, every answer shows its sources
  (title, author, date, link) in the UI, and the remaining sources (WHO, CDC, MedlinePlus, the journal article and the
  ICMR/ICMR-NIN documents) are accepted for use on that basis. The assistant's attribution is displayed with each answer
  and summarised in README.md ("Sources, licensing and attribution"). Revisit before any monetisation, paid or ad-supported
  hosting, or use inside a commercial product: WHO and the journal are CC BY-NC-SA (non-commercial, share-alike) and
  the ICMR-NIN Dietary Guidelines state reproduction is for personal use with acknowledgement, otherwise needing NIN's permission.

- 2026-11-20 - WHO (Tier 2, licence already reviewed) and CDC (Tier 2, licence already reviewed): 31 WHO fact sheets
  (influenza, diabetes, dengue, hepatitis A/B/C, antimicrobial resistance, sodium reduction, hypertension, dyslipidaemia, kidney
  disease, obesity, malaria, chikungunya, anxiety, snakebite, animal bites, COPD, healthy diet, infant feeding, physical activity,
  cervical/breast/colorectal cancer, measles, cholera, sepsis, pre-eclampsia, HIV, heat and health, scabies) and 16 CDC pages
  (flu: about, types, symptoms, spread, treatment, cold vs flu, prevention, flu and diabetes, flu and kidney disease; diabetes:
  ketoacidosis, immune system, symptoms, managing blood sugar, low blood sugar; high blood pressure; cholesterol) added as text only
  (no images), via the project's fetcher (robots.txt respected, 1.5 s between requests) with a generic identity - the fetcher's
  default identity includes the FETCH_CONTACT email, which was deliberately NOT sent. Fixed a fetcher bug found on the way:
  pages named .../index.html overwrote one another (src/ingestion/fetch_sources.py filename_for).
