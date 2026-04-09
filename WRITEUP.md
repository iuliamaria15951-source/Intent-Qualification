# Veridion Engineering Challenge - Intent Qualification System
*Soluția mea pentru sistemul offline de calificare a intenției*

---

## 3.1 Abordarea (Approach)

**Arhitectura Sistemului**
Când am început challenge-ul, instinctul inițial a fost să apelez la o arhitectură bazată pe modele LLM masive. Totuși, recitind cerința legată de utilitatea în mediul real, mi-am dat seama că un astfel de sistem ar eșua rapid la scalare din cauza costurilor și a vitezei. Astfel, am pivotat și am construit un pipeline NLP multi-stagiu 100% offline, extrem de ușor și ieftin de rulat.

**Componentele pe care le-am construit și cum se leagă:**
1. **QueryAnalyzer**: Am scris un utilitar bazat pe expresii regulate (RegEx) care acționează ca o primă sită. Rolul lui e să scoată din limbajul natural constrângerile stricte ("hard constraints" - ex: peste 1000 de angajați, locația).
2. **CompanyFilter**: Un strat de filtrare `O(1)` scris în Pandas. Aici se elimină fulgerător candidații care sfidează matematica de bază din JSON (ex: au sub 1000 de angajați). Cu asta, salvez enorm de mult procesor mai târziu.
3. **Modelul ML (TF-IDF Vectorizer + Cosine Similarity)**: 
    * Aici intervine magia de NLP. Am folosit `scikit-learn` pentru a transforma descrierile și domeniile companiilor în "Vectori Embeddings" folosind **TF-IDF**. Am ales asta pentru că TF-IDF penalizează natural cuvintele de umplutură și dă super-valoare cuvintelor foarte specifice (ex "Fintech"). Am setat algoritmul să folosească și N-grame pentru a prinde ceva context local din fraze.
    * Apoi aplic o **Cosine Similarity** între vectorul query-ului și vectorii companiilor rămase. E matematică directă, spațială, care îmi arată cine e cel mai relevant semantic.
4. **DeepHeuristicQualifier**: Filtrul meu logic de la final pentru acele *edge-cases* de business unde TF-IDF pur și simplu nu are minte să gândească. (De exemplu, ca să știe diferența dintre un furnizor de materiale de bănci și o bancă în sine).

**De ce am ales designul ăsta?**
Pentru că imită cel mai bine un "funnel" (o pâlnie) de căutare din producție. Arhitectura îmi oferă cost absolut 0 la fiecare rulare, viteză de execuție uriașă pe CPU local și un lucru pe care LLM-urile cu greu îl dau perfect: explicabilitate clară la fiecare respingere.

---

## 3.2 Compromisuri (Tradeoffs)

**Pentru ce am optimizat?**
*   **Cost și Viteză:** Totul rulează local, din memorie. Folosind vectori rari (sparse) din scikit-learn, am evitat încărcarea unui model PyTorch de câțiva GB doar pentru extragerea intenției. E gratis și instant.
*   **Robustețea la date lipsă (Data Sparsity):** Știu că în lumea reală câmpurile dintr-un JSON sunt des lipsă (`null`). M-am folosit intenționat de principiul *"Benefit of the Doubt"*. De exemplu, dacă un utilizator caută companii cu >100M revenue, iar companiei respective îi lipsește acest câmp, am mapat `.fillna(np.inf)` în Pandas. Dacă nu știu valoarea, o las să treacă de acest filtru strict pentru a fi evaluată pe calitatea descrierii semantice.
*   **Explicabilitate:** Vreau să pot face mereu debug la script. Fiecare decizie vine cu o coloană de `Reason`.

**Ce compromisuri am făcut conștient?**
*   Am renunțat la "inteligența semantică profundă". Sistemul meu TF-IDF nu face diferența între cuvinte sarcastice, negații subtile sau gramatică alambicată, cum ar face-o un BERT. Caută strict densitate de cuvinte cheie. E un trade-off pe care l-am acceptat bucuroasă în favoarea performanței.

---

## 3.3 Analiza Erorilor (Error Analysis)

**Unde are sistemul de suferit:**
Limita principală a logicii mele (*bag-of-words*/n-grame) este ceea ce eu numesc **"Cecitatea similarității"**. 

**Un exemplu care mi-a bătut capul:**
La query-ul *"Fast-growing fintech companies competing with traditional banks"*, partea matematică (TF-IDF) a explodat de bucurie și mi-a dat scoruri uriașe pentru companii care... erau ele însele bănci tradiționale! De ce? Pentru că fix acele cuvinte apăreau în profilul lor. TF-IDF nu înțelege conceptul antagonic de "competing with". 
Pentru a petici asta, am fost nevoită să scriu de mână logica în `DeepHeuristicQualifier`. Așadar, oriunde nu scriu asemenea reguli manuale pentru a înțelege conceptul de furnizor vs client, TF-IDF riscă să fie orbit de similaritate.

---

## 3.4 Scalarea (La 100,000+ companii)

Codul actual se simte perfect în câteva sute/mii de date. Dar dacă mâine ar trebui să fac asta pe milioane:
1.  Aș scoate filtrarea Pandas `O(1)` de pe RAM și aș muta filtrarea pe venit/angajați direct la baza de date (cum ar fi un PostgreSQL indexat pe B-Trees).
2.  Aș arunca complet TfidfVectorizer din Python și aș băga textele într-un cluster ElasticSearch. Engine-ul lor se bazează pe algoritmi BM25, care sunt practic fratele mai mare și mult, mult mai rapid al TF-IDF-ului construit de mine aici.
3.   Aș lipi un layer de cache deasupra la `QueryAnalyzer` ca să nu rulez RegEx-urile de două ori pentru aceeași interogare de la utilizatori diferiți.

---

## 3.5 Moduri de Eșec & Monitorizare (Failure Modes)

**Când va fi sistemul hiper-confident dar complet pe lângă subiect?**
Dacă o companie IT este extrem de verbioasă și își descrie toți clienții în `target_markets` și `description` (ex: "Facem soft pentru ferme de animale, agricultură ecologică, tractoare, semințe"). Vectorul TF-IDF se va inunda cu termeni agricoli și va jura cu mâna pe inimă că a găsit o Fermă dacă cineva caută exact asta.

**Cum aș prinde aceste defecte în producție:**
1.  **Monitorizarea Scorului TF-IDF de top:** Dacă observ că pentru anumite interogări chiar și "cel mai relevant" rezultat de-abia atinge un scor TF-IDF de 0.015, e clar că interogarea a fost extrem de atipică și aș putea seta un prag minim (Threshold) ca să zică "Nu știu", în loc să returneze rezultate de umplutură.
2.  **Drop-off Rate exagerat:** Dacă filtrul fix cu RegEx și Pandas taie 99.9% din rânduri instant, mi-ar ridica un steag roșu că parser-ul regex a fost prea agresiv pe ceva ce utilizatorul nu a vrut neapărat să fie "hard filter".
3.  **Logs Analytics:** Aș grupa log-urile din coloana mea "Reason". Dacă văd că sute de companii primesc mesajul de limitare Heuristică, mi-ar sugera că ceva în industrie s-a schimbat, cuvântul "SaaS" s-a transformat în alt buzzword, și eu trebuie să actualizez dicționarul.

---

## Răspunsuri la Gândire Critică (Critical Thinking)

*   **Unde funcționează perfect?** Excelează când utilizatorul scrie interogări foarte bogate în "buzzwords" corporatiste, pentru că vectorii se aliniază imaculat, fiind mult mai iertător decât un string match exact.
*   **Ce asumpții am făcut la design:** Am asumat că JSON-urile sunt totuși structurate (chiar dacă uneori incomplete) și că nimeni nu va scrie intenții folosind limbaj poetic sau cu ortografie intenționat foarte proastă. 
*   **Următorul pas major de îmbunătățire?**
Pentru un startup cu buget mai mare, aș păstra structura actuală exact așa cum este pe post de **Stage 1 (Retrieval RAG)** - ieftin și super-rapid care să îmi limiteze muntele de companii la doar top 20 candidați. Apoi, doar pentru acei 20, aș lega un LLM mai mic care chiar să aibă inteligență semantică și să facă punctaj final între ei. Acesta ar fi "the best of both worlds".

---

## 3.6 Utilizare AI

Pentru o transparență totală, vreau să menționez felul în care m-am folosit de instrumente AI pe parcursul lucrului la acest challenge:
* **Debugging & Refactoring pe alocuri:** Am folosit funcții AI pe post de "pair programmer" ocazional pentru a naviga prin unele limitări Pandas sau pentru a mă ajuta la o analiză rapidă pe traceback-ul anumitor erori de codare și randare rezultate de la datasetul masiv JSONL. Soluția logică de arhitectură a fost a mea, dar uneltele AI ajută enorm la viteză și evitare de limitări.
* **Structurarea și rafinarea acestui Writeup:** Am formulat eu trade-off-urile, arhitectura și deciziile tehnice de bază, dar ulterior am rugat AI-ul să mă ajute să preiau notițele și drafturile din mintea mea și să-i dea o structură coerentă, o aranjare armonioasă a Markdown-ului și să sune cursiv și profesional.
