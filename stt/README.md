# luna-stt

Speech-to-text for the Luna assistant: the step after the wake word
([luna-wakeword](https://github.com/IIIzaninIII/luna-wakeword)) and the command cut
([luna-vad](https://github.com/IIIzaninIII/luna-vad)). Brazilian Portuguese first, local, on Windows.

Status: choosing the model. [`stt_bench/`](stt_bench) compares the candidates on short spoken commands;
Cohere Transcribe 2 leads, and is fast enough on the CPU. The library comes after that decision.

Audio, transcripts and model weights are never in this repository.
