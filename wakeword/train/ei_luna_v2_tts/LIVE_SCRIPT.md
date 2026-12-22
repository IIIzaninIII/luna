# Live test script: v2_tts, threshold 0.7

Speak into the headset (A50), in a normal voice. Wait **about 3 seconds** between lines.
A line shows up in the terminal at every trigger. When done, press **Ctrl+C** in the terminal.
The lines to say are Portuguese on purpose.

## A. "ei luna" alone (should fire 5 times)
1. ei luna
2. ei luna
3. ei luna
4. ei luna
5. ei luna

## B. Run-on sentence, no pause after "luna" (v1 failed here)
6. ei luna liga a luz da sala
7. ei luna que horas são
8. ei luna toca uma música
9. ei luna desliga a televisão
10. ei luna qual a previsão do tempo

## C. Sentence with a pause after "luna"
11. ei luna, abre o navegador
12. olha, ei luna, me lembra de comprar pão

## D. Similar phrases (should NOT fire)
13. ei lua
14. ei lona
15. ei lula
16. ei luma
17. a aluna chegou
18. luna

## E. Normal conversation (should NOT fire)
19. hoje a lua está bonita
20. a Luana ligou mais cedo
21. vou ver a Bruna amanhã
