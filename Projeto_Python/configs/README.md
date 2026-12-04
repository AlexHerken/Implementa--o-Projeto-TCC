# Configurações dos experimentos

Esta pasta receberá os parâmetros definitivos de cada modelo depois dos testes piloto.

Os valores finais de épocas, tamanho do lote, taxa de aprendizado, paciência e estratégia
de congelamento não devem ser registrados antes da validação na GPU disponível.

Nos pilotos, será usado batch efetivo 16: a EfficientNetB0 terá batch físico 16 e a
ViT-B/16 terá batch físico 4 com quatro passos de acumulação de gradientes.

