# Sjekklister

## Før en fase starter
- Kontrakt og konstanter er skrevet ned med eksakte verdier.
- Oppdragene overlapper ikke i filer.
- Testkommandoer er kjent og fungerer på nåværende kode.

## Etter hvert oppdrag
- Tester, lint og bygg kjørt av deg, med exit-kode sjekket.
- Diffen er lest. Ingen tester slettet, hoppet over eller svekket for å bli grønne.
- Ingen hemmeligheter, lokale testfiler eller genererte artefakter i `git status`.
- GUI: skjermbilder før/etter på desktop og mobil er sett på.

## Etter hver fase
- Uavhengig gjennomgang er gjort, og funn er rettet med tester.
- Fasen er committet med beskrivende meldinger og pushet til arbeidsbranchen.

## Før merge
- Main er porta inn, testene kjørt på nytt.
- PR har beskrivelse av endring og testing.
- CI er grønn.
- Brukeren har sagt ja til akkurat denne mergen.

## Etter deploy
- Helsesjekk svarer som forventet.
- CORS testet med produksjonens faktiske opprinnelse.
- Røyktest i nettleser: siden laster, ingen konsollfeil eller feilede kall.
- Ny funksjon eller tekst er bekreftet i det deployede bygget, og sjekken selv er kontrollert.
- Brukeren har fått kort beskjed om hva som er ute og hva som gjenstår.
