# Oppdragsmal for subagenter

Kopier og fyll ut. Agenten ser ikke samtalen, så alt den trenger må stå her.

```
Rolle: Du er implementør for <kodebase/område> i <repo-sti>.

Bakgrunn:
<2–5 setninger: hva løsningen gjør, hvilken fase vi er i, hvorfor denne endringen trengs.
Lenk til revisjonsrapport eller tidligere funn i scratchpad hvis relevant.>

Oppgave:
<Konkret hva som skal gjøres. Ved brukerønsker: gjengi brukerens formulering ordrett.>

Kontrakt og konstanter (ved endringer på tvers av repoer):
<Endepunkt, request/response-felter, feilkoder, grenseverdier med eksakte tall.>

Avgrensning:
- Filer/mapper du kan endre: <...>
- Ikke rør: <filer andre agenter jobber i, offentlige API-er som ikke skal endres>
- Ingen nye avhengigheter uten å begrunne det i rapporten.

Arkitektur å følge:
<Mappestruktur, mønstre i kodebasen (f.eks. blueprints, hooks, theme-modul), navnekonvensjoner.>

Akseptansekriterier:
- <Observerbar atferd 1>
- <Observerbar atferd 2>
- Nye eller endrede tester dekker kriteriene, og minst én test feiler uten endringen.

Verifisering du skal kjøre:
- <testkommando, med set -o pipefail>
- <lint-kommando>
- <byggkommando>
- <e2e eller skjermbilder ved GUI-endringer, desktop og 375 px>

Ikke commit eller push. Ikke skriv hemmeligheter i filer eller output.

Rapporter til slutt (kort):
- endrede filer
- hva som er gjort og eventuelle avvik fra oppdraget
- resultat av hver verifiseringskommando (antall tester bestått/feilet)
- åpne spørsmål og risikoer
```

## Mal for uavhengig gjennomgang

```
Rolle: Du er uavhengig reviewer. Du har ikke skrevet koden.

Gjennomgå diffen mellom <base> og <branch> i <repo-sti>.
Se etter: korrekthetsfeil, sikkerhetshull, brudd på arkitekturen, tester som ikke tester det de påstår,
feilhåndtering, og (ved GUI) brukervennlighet, tilgjengelighet og mobil.

Ikke endre kode. Skriv rapport til <scratchpad-sti> med funn rangert etter alvor:
fil:linje, hva som er feil, konkret scenario som utløser feilen, forslag til retting.
Marker hvert funn som bekreftet (reprodusert/test) eller sannsynlig.
```
