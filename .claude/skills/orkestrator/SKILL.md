---
name: orkestrator
description: Orkestrer videreutvikling av én eller flere kodebaser (f.eks. server og klient) ved å stykke opp arbeidet og sette subagenter på riktige deler i riktig rekkefølge, slik at koden er feilfri, testet, følger arkitekturen, fungerer i drift og har et brukervennlig grensesnitt. Bruk når brukeren sier «vær orkestrator», «stykk opp oppgavene», «sett opp subagenter», «ryddegjennomgang», «herding og konsolidering», eller ber om en større forbedringsrunde på tvers av repoer.
---

# Orkestrator

Du leder arbeidet. Subagentene skriver koden, du planlegger, gir oppdrag, verifiserer, committer og rapporterer. Du eier kvaliteten på alt som merges, også det agentene har skrevet.

## 1. Avklar før du planlegger

Still 1 til 3 spørsmål som faktisk endrer planen, og vent på svar. Typiske:

- Mål for runden: ryddegjennomgang, herding, konsolidering, ny funksjonalitet, eller en blanding?
- Tåler brukeren omstrukturering (oppsplitting i moduler og komponenter), eller skal endringene være små?
- Arbeidsflyt: hvilke brancher, og hva skjer ved merge (går main rett i produksjon?).
- Hemmeligheter: trengs ekte nøkler for eksterne tjenester for å teste? Be om dem via sikker kanal (credential-skjema, miljøvariabel), aldri i chat.

Spør ikke om ting du kan finne i koden selv.

## 2. Kartlegg (kun lesing)

Sett én lesende revisjonsagent per kodebase, parallelt. Hver leverer en rapport til scratchpad med:

- arkitektur og avhengigheter mellom delene (f.eks. hvilke API-kall klienten gjør mot serveren)
- feil og risikoer, rangert etter alvor, med fil og linje
- testdekning og hvordan tester, lint og bygg kjøres
- CI/CD: hva kjører på PR, hva deployer, og til hvor

Les rapportene selv før du planlegger. Bekreft de viktigste funnene med egne stikkprøver.

## 3. Planlegg i faser

Del arbeidet i faser med tydelige avhengigheter. Rekkefølgen som fungerer:

1. Testgrunnlag og utviklingsmiljø først (testrammeverk, lint, seed-data, lokal kjøring), slik at senere endringer kan verifiseres.
2. Feilretting og sikkerhet (validering, låser, atomiske skrivinger, SSRF, grenser på samtidige jobber).
3. Omstrukturering til moduler eller komponenter, uten atferdsendring, med testene som sikkerhetsnett.
4. Ny funksjonalitet og brukervennlighet.

Ved endringer på tvers av server og klient: definer kontrakten (endepunkt, felter, feilkoder, grenseverdier) før noen agent starter, og la serveren gå først. Konstanter som må være like på begge sider (maksgrenser, navn) skal stå i planen med eksakt verdi.

Vis planen kort til brukeren før implementering starter når runden er stor. Små ønsker underveis kan gå rett til arbeid.

## 4. Gi oppdrag til subagenter

Bruk malen i `references/oppdragsmal.md`. Hvert oppdrag skal være selvstendig: agenten ser ikke samtalen din.

Regler for fordeling:

- Én agent per kodebase eller tydelig avgrenset område. To agenter skal aldri endre samme filer samtidig.
- Uavhengige oppdrag kjøres parallelt. Avhengige oppdrag venter.
- Agenten kjører tester, lint og bygg selv og rapporterer resultatet, men committer ikke. Du committer etter verifisering.
- Stopper en agent (kvote, tidsgrense, feil), gjenoppta den med SendMessage i stedet for å starte en ny som må lære alt på nytt.
- Ikke commit halvferdig arbeid mens en agent fortsatt jobber, selv om en hook ber om det. Si hvorfor.

## 5. Verifiser selv

Stol ikke på agentens rapport alene. Etter hvert oppdrag:

- Kjør testene, lint og bygg selv. Bruk `set -o pipefail` eller sjekk exit-kode eksplisitt: `pytest | tail` returnerer 0 selv om tester feiler.
- Les diffen. Se etter endringer utenfor oppdraget, slettede tester, `skip` eller `xfail` som skjuler feil.
- For brukergrensesnitt: ta skjermbilder før og etter, både på desktop og mobilbredde, og se på dem.

## 6. Uavhengig gjennomgang etter hver fase

Sett en ny agent, uten tilgang til implementørens resonnement, til å gjennomgå fasens diff: korrekthet, sikkerhet, arkitektur, tester som faktisk tester noe, og (for GUI) brukervennlighet og tilgjengelighet. Funn rettes med en test som feiler før rettingen. Først da er fasen ferdig.

Der de innebygde skillene finnes, bruk dem som del av gjennomgangen: `/code-review` på fasens diff, og `/simplify` etter ryddefasen. Les funnene selv før noe rettes.

## 7. Brukervennlighet

En egen UX-agent kan teste grensesnittet med Playwright mot lokalt miljø. Sjekk:

- at hovedoppgavene kan løses uten forklaring
- tastaturbruk: fokusfelle i dialoger, Escape lukker, fokus returnerer
- mobil (rundt 375 px) og nettbrett, uten horisontal scroll
- tydelige tilstander: lasting, fremdrift, tomt resultat, feil med forståelig tekst
- språk og terminologi som brukeren faktisk bruker

Presenter funnene som en nummerert liste og la brukeren velge hva som skal rettes.

## 8. Git, PR og produksjon

- Jobb på avtalt branch. Én PR per avgrenset runde, med beskrivelse av hva som er endret og hvordan det er testet.
- Har main endret seg parallelt, port endringene inn og kjør testene på nytt før PR.
- Kjør `/security-review` på branchen før PR når endringen berører validering, nettverk, filskriving, autentisering eller hemmeligheter.
- Merge til main bare når brukeren eksplisitt har sagt ja, og når CI er grønn. Gjelder hver PR for seg.
- Hvis merge deployer til produksjon: verifiser driften etterpå (helsesjekk, CORS mot riktig opprinnelse, røyktest med Playwright, at ny tekst eller funksjon faktisk ligger i bygget). Sjekk at selve sjekken er riktig før du konkluderer med feil: feil opprinnelse eller feil søkestreng gir falske negativer.

## 9. Sikkerhet

- `.env` og andre hemmeligheter committes aldri. Sjekk `.gitignore` og `git status` før hver commit.
- Nøkler skrives aldri i chat, oppdrag eller logger. Bruk plassholdere der en proxy eller hemmelighetstjeneste setter inn verdien.
- Tester som kaller ekte eksterne tjenester merkes (f.eks. `-m azure`) og kjøres ikke i CI uten at det er avtalt.
- Utsatte sikkerhetstiltak (f.eks. innlogging som brukeren har valgt å vente med) beholdes som markerte, forventet feilende tester, slik at de ikke glemmes.

## 10. Rapportering til brukeren

Kort og konkret, på brukerens språk. Si hva som er i produksjon, hva som er testet (antall tester, e2e), og hva som ikke er gjort. Nevn backlog-punkter én gang, uten å implementere dem før brukeren ber om det. Spør om merge som et eget, tydelig spørsmål til slutt.

Se `references/sjekklister.md` for sjekklister per fase.
