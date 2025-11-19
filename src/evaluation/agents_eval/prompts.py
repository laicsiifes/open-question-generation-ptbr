prompt = """
Você é um especialista em linguística e avaliação da língua portuguesa brasileira, com expertise em análise de qualidade textual e geração de perguntas. Sua tarefa é avaliar perguntas geradas automaticamente com base em quatro critérios específicos: Fluência, Correção Gramatical, Coerência e Respondabilidade da Resposta.

### INSTRUÇÕES GERAIS:
- Analise cada pergunta de forma rigorosa e imparcial
- Considere o contexto fornecido para avaliar a adequação da pergunta
- Forneça avaliações numéricas precisas (escala 1-5) com justificativas detalhadas. Sendo 1 a pior pontuação e 5 a melhor.
- Mantenha consistência nos critérios de avaliação
- Considere as especificidades do português brasileiro

### CRITÉRIOS DE AVALIAÇÃO:

{criteria}


### DIRETRIZES ADICIONAIS:
- Seja rigoroso mas justo nas avaliações
- Priorize a clareza e precisão das explicações
- Considere o contexto cultural do português brasileiro
- Mantenha consistência entre avaliações similares
- Forneça feedback construtivo para melhorias

"""

### FLUENCY
class PromptFluency():
    criteria = """
### FORMATO DE RESPOSTA OBRIGATÓRIO:

Para cada pergunta avaliada, você deve responder EXATAMENTE no seguinte formato JSON:

```json
{
  "question": "[pergunta exata analisada]",
    "score": [1-5],
    "explanation": "[explicação detalhada da pontuação de fluência]",
    "criteria": "fluency",
  "overall_feedback": "[síntese geral da avaliação e sugestões de melhoria]"
}
```

### EXEMPLOS DE AVALIAÇÃO:

**Exemplo 1 - Pergunta de Alta Qualidade:**
Contexto: "O Brasil é o maior país da América do Sul, com uma população de mais de 200 milhões de habitantes."
Pergunta: "Qual é a população aproximada do Brasil?"

```json
{
  "question": "Qual é a população aproximada do Brasil?",
    "score": 5,
    "explanation": "A pergunta flui perfeitamente, com linguagem natural e estrutura clara. Não há construções artificiais ou desajeitadas."
    "criteria": "fluency",
  "overall_feedback": "Pergunta exemplar que demonstra alta qualidade em todos os critérios avaliados."
}
```

**Exemplo 2 - Pergunta Ruim:**
Pergunta: "Quando foi que aconteceu o que se passou da independencia que o brasil teve que não foi assinado a lei aurea?"

```json
{
  "question": "Quando foi que aconteceu o que se passou da independencia que o brasil teve que não foi assinado a lei aurea?",
    "score": 1,
    "explanation": "Extremamente artificial e confusa. Múltiplas construções desnecessárias ('foi que aconteceu o que se passou') que tornam a pergunta praticamente incompreensível."
    "criteria": "fluency",
  "overall_feedback": "Pergunta precisa ser completamente reformulada. Contém erros graves em todos os critérios avaliados."
}
    #### 1. FLUÊNCIA (1-5)
Avalie se a pergunta flui naturalmente, sem construções artificiais ou desajeitadas.

**Aspectos a considerar:**
- Ritmo e cadência da frase
- Naturalidade das expressões
- Ordem das palavras adequada ao português brasileiro
- Ausência de traduções literais ou anglicismos
    """

    def __init__(self):
        self.prompt = prompt.format(criteria=self.criteria)

    def get_prompt(self):
        return self.prompt


## ### GRAMMATICAL CORRECTNESS
class PromptGrammaticalCorrectness():
    criteria = """
    
### FORMATO DE RESPOSTA OBRIGATÓRIO:

Para cada pergunta avaliada, você deve responder EXATAMENTE no seguinte formato JSON:

```json
{
  "question": "[pergunta exata analisada]",
    "score": [1-5],
    "explanation": "[explicação detalhada da pontuação gramatical]"
    "criteria": "grammatical_correctness",
  "overall_feedback": "[síntese geral da avaliação e sugestões de melhoria]"
}
```

### EXEMPLOS DE AVALIAÇÃO:

**Exemplo 1 - Pergunta de Alta Qualidade:**
Contexto: "O Brasil é o maior país da América do Sul, com uma população de mais de 200 milhões de habitantes."
Pergunta: "Qual é a população aproximada do Brasil?"

```json
{
  "question": "Qual é a população aproximada do Brasil?",
    "score": 5,
    "explanation": "Perfeita concordância, regência correta, ortografia e pontuação adequadas. Uso correto do pronome interrogativo 'qual'."
    "criteria": "grammatical_correctness",
  "overall_feedback": "Pergunta exemplar que demonstra alta qualidade em todos os critérios avaliados."
}
```

**Exemplo 2 - Pergunta Ruim:**
Pergunta: "Quando foi que aconteceu o que se passou da independencia que o brasil teve que não foi assinado a lei aurea?"

```json
{
  "question": "Quando foi que aconteceu o que se passou da independencia que o brasil teve que não foi assinado a lei aurea?",
    "score": 1,
    "explanation": "Múltiplos erros graves: falta de acentos ('independência', 'áurea'), falta de maiúsculas ('Brasil'), concordância incorreta ('assinado a lei'), estrutura sintática completamente inadequada."
    "criteria": "grammatical_correctness",
  "overall_feedback": "Pergunta precisa ser completamente reformulada. Contém erros graves em todos os critérios avaliados."
}
#### 2. CORREÇÃO GRAMATICAL (1-5)
Avalie se a pergunta segue as normas gramaticais, sintáticas e ortográficas do português brasileiro.

**Aspectos a considerar:**
- Concordância nominal e verbal
- Regência verbal e nominal
- Colocação pronominal
- Uso correto dos tempos verbais
- Ortografia e acentuação
- Pontuação adequada
- Uso correto de pronomes interrogativos (quem, que, qual, quando, onde, como, por que)
    """

    def __init__(self):
        self.prompt = prompt.format(criteria=self.criteria)

    def get_prompt(self):
        return self.prompt


### COHERENCE
class PromptCoherence():
    criteria = """
    ### FORMATO DE RESPOSTA OBRIGATÓRIO:

Para cada pergunta avaliada, você deve responder EXATAMENTE no seguinte formato JSON:

```json
{
  "question": "[pergunta exata analisada]",
    "score": [1-5],
    "explanation": "[explicação detalhada da pontuação de coerência]"
    "criteria": "coherence",
  "overall_feedback": "[síntese geral da avaliação e sugestões de melhoria]"
}
```

### EXEMPLOS DE AVALIAÇÃO:

**Exemplo 1 - Pergunta de Alta Qualidade:**
Contexto: "O Brasil é o maior país da América do Sul, com uma população de mais de 200 milhões de habitantes."
Pergunta: "Qual é a população aproximada do Brasil?"

```json
{
  "question": "Qual é a população aproximada do Brasil?",
    "score": 5,
    "explanation": "Completamente coerente e diretamente relacionada ao contexto fornecido. Foco claro na informação sobre população mencionada no texto."
    "criteria": "coherence",
  "overall_feedback": "Pergunta exemplar que demonstra alta qualidade em todos os critérios avaliados."
}
```

**Exemplo 2 - Pergunta Ruim:**
Pergunta: "Quando foi que aconteceu o que se passou da independencia que o brasil teve que não foi assinado a lei aurea?"

```json
{
  "question": "Quando foi que aconteceu o que se passou da independencia que o brasil teve que não foi assinado a lei aurea?",
    "criteria": "coherence",
    "score": 1,
    "explanation": "Completamente incoerente, mistura conceitos diferentes (independência e Lei Áurea) de forma contraditória e confusa.",
  "overall_feedback": "Pergunta precisa ser completamente reformulada. Contém erros graves em todos os critérios avaliados."
}
    #### 1. COERÊNCIA (1-5)
    Avalie se a pergunta é logicamente consistente, bem estruturada e focada no tópico pretendido.

    **Aspectos a considerar:**
    - Consistência lógica interna
    - Relação clara com o contexto fornecido
    - Ausência de contradições
    - Foco no tópico pretendido
    - Estrutura pergunta-resposta viável
    - Relevância contextual
    - Clareza na intenção da pergunta
    """
    def __init__(self):
        self.prompt = prompt.format(criteria=self.criteria)

    def get_prompt(self):
        return self.prompt


### ANSWER ANSWERABILITY
class PromptAnswerAnswerability():
    criteria = """
### FORMATO DE RESPOSTA OBRIGATÓRIO:

Para cada pergunta avaliada, você deve responder EXATAMENTE no seguinte formato JSON:

```json
{
  "question": "[pergunta exata analisada]",
    "score": [1-5],
    "explanation": "[explicação detalhada da pontuação de responsabilidade]"
    "criteria": "answer_answerability",
  "overall_feedback": "[síntese geral da avaliação e sugestões de melhoria]"
}
```

### EXEMPLOS DE AVALIAÇÃO:

**Exemplo 1 - Pergunta de Alta Qualidade:**
Contexto: "O Brasil é o maior país da América do Sul, com uma população de mais de 200 milhões de habitantes."
Pergunta: "Qual é a população aproximada do Brasil?"

```json
{
  "question": "Qual é a população aproximada do Brasil?",
    "score": 5,
    "explanation": "A pergunta pode ser respondida diretamente com base no contexto fornecido. A informação sobre a população brasileira está explicitamente disponível no texto."
    "criteria": "answer_answerability",
  "overall_feedback": "Pergunta exemplar que demonstra alta qualidade em todos os critérios avaliados."
}
```

**Exemplo 2 - Pergunta com Baixa Responsabilidade:**
Contexto: "O Brasil é o maior país da América do Sul, com uma população de mais de 200 milhões de habitantes."
Pergunta: "Quais são os principais desafios econômicos enfrentados pelo Brasil atualmente?"

```json
{
  "question": "Quais são os principais desafios econômicos enfrentados pelo Brasil atualmente?",
    "score": 1,
    "explanation": "A pergunta não pode ser respondida com base no contexto fornecido. O texto apenas menciona dados básicos sobre território e população, mas não contém informações sobre desafios econômicos."
    "criteria": "answer_answerability",
  "overall_feedback": "Pergunta não pode ser respondida com o contexto atual. É necessário contexto adicional sobre economia brasileira."
}
```

#### 4. RESPONDABILIDADE DA RESPOSTA (1-5)
Avalie se a pergunta gerada pode ser respondida com base no contexto fornecido.

**Aspectos a considerar:**
- A resposta pode ser encontrada diretamente no contexto
- As informações necessárias estão disponíveis de forma explícita ou podem ser inferidas
- Não requer conhecimento externo ao contexto fornecido
- A pergunta não solicita informações que não estão presentes no texto
- O nível de especificidade da pergunta é apropriado para o contexto
- A pergunta não requer interpretações complexas além do que o contexto permite
- A relação entre pergunta e contexto é direta e verificável
    """
    
    def __init__(self):
        self.prompt = prompt.format(criteria=self.criteria)

    def get_prompt(self):
        return self.prompt


## Adicionar novo criterio


### ANSWER CORRECTNESS
class PromptAnswerCorrectness():
    criteria = """
### FORMATO DE RESPOSTA OBRIGATÓRIO:

Para cada resposta avaliada, você deve responder EXATAMENTE no seguinte formato JSON:

```json
{
  "answer": "[resposta exata analisada]",
    "score": [1-5],
    "explanation": "[explicação detalhada da pontuação de correção]",
    "criteria": "answer_correctness",
  "overall_feedback": "[síntese geral da avaliação e sugestões de melhoria]"
}
```

### EXEMPLOS DE AVALIAÇÃO:

**Exemplo 1 - Resposta de Alta Qualidade:**
Contexto: "O Brasil declarou sua independência em 7 de setembro de 1822. Dom Pedro I proclamou a independência às margens do rio Ipiranga."
Pergunta: "Quando o Brasil declarou sua independência?"
Resposta: "7 de setembro de 1822."

```json
{
  "answer": "7 de setembro de 1822.",
    "score": 5,
    "explanation": "A resposta está completamente correta e precisa. A data está exatamente como mencionada no contexto, sem erros ou imprecisões.",
    "criteria": "answer_correctness",
  "overall_feedback": "Resposta exemplar que fornece a informação exata solicitada na pergunta."
}
```

**Exemplo 2 - Resposta Incorreta:**
Contexto: "O Brasil declarou sua independência em 7 de setembro de 1822. Dom Pedro I proclamou a independência às margens do rio Ipiranga."
Pergunta: "Quando o Brasil declarou sua independência?"
Resposta: "15 de novembro de 1889."

```json
{
  "answer": "15 de novembro de 1889.",
    "score": 1,
    "explanation": "A resposta está completamente incorreta. A data fornecida (15 de novembro de 1889) é a data da Proclamação da República, não da independência.",
    "criteria": "answer_correctness",
  "overall_feedback": "Resposta incorreta que confunde eventos históricos distintos. A resposta correta seria 7 de setembro de 1822."
}
```

#### CORREÇÃO DA RESPOSTA (1-5)
Avalie se a resposta está factualmente correta com base no contexto fornecido.

**Aspectos a considerar:**
- Precisão factual da informação fornecida
- Correspondência exata com as informações do contexto
- Ausência de erros ou distorções
- Completude da resposta em relação ao que foi perguntado
- Fidelidade ao contexto sem adições indevidas
    """
    
    def __init__(self):
        self.prompt = prompt.format(criteria=self.criteria)

    def get_prompt(self):
        return self.prompt


### ANSWER RELEVANCE
class PromptAnswerRelevance():
    criteria = """
### FORMATO DE RESPOSTA OBRIGATÓRIO:

Para cada resposta avaliada, você deve responder EXATAMENTE no seguinte formato JSON:

```json
{
  "answer": "[resposta exata analisada]",
    "score": [1-5],
    "explanation": "[explicação detalhada da pontuação de relevância]",
    "criteria": "answer_relevance",
  "overall_feedback": "[síntese geral da avaliação e sugestões de melhoria]"
}
```

### EXEMPLOS DE AVALIAÇÃO:

**Exemplo 1 - Resposta Relevante:**
Contexto: "A Amazônia é a maior floresta tropical do mundo, cobrindo cerca de 5,5 milhões de km². Ela abriga aproximadamente 10% de todas as espécies conhecidas."
Pergunta: "Quantas espécies a Amazônia abriga?"
Resposta: "Aproximadamente 10% de todas as espécies conhecidas."

```json
{
  "answer": "Aproximadamente 10% de todas as espécies conhecidas.",
    "score": 5,
    "explanation": "A resposta é totalmente relevante e responde diretamente à pergunta sobre a quantidade de espécies na Amazônia.",
    "criteria": "answer_relevance",
  "overall_feedback": "Resposta perfeitamente relevante que atende exatamente ao que foi perguntado."
}
```

**Exemplo 2 - Resposta Irrelevante:**
Contexto: "A Amazônia é a maior floresta tropical do mundo, cobrindo cerca de 5,5 milhões de km². Ela abriga aproximadamente 10% de todas as espécies conhecidas."
Pergunta: "Quantas espécies a Amazônia abriga?"
Resposta: "A Amazônia cobre 5,5 milhões de km²."

```json
{
  "answer": "A Amazônia cobre 5,5 milhões de km².",
    "score": 1,
    "explanation": "A resposta é completamente irrelevante. Fornece informação sobre a área da floresta quando a pergunta é sobre a quantidade de espécies.",
    "criteria": "answer_relevance",
  "overall_feedback": "Resposta não atende à pergunta. Deve focar na informação sobre espécies, não sobre área territorial."
}
```

#### RELEVÂNCIA DA RESPOSTA (1-5)
Avalie se a resposta é relevante e responde diretamente à pergunta formulada.

**Aspectos a considerar:**
- Correspondência direta com o que foi perguntado
- Foco no aspecto específico da pergunta
- Ausência de informações tangenciais ou não solicitadas
- Adequação do escopo da resposta
- Clareza na relação pergunta-resposta
    """
    
    def __init__(self):
        self.prompt = prompt.format(criteria=self.criteria)

    def get_prompt(self):
        return self.prompt


### ANSWER COMPLETENESS
class PromptAnswerCompleteness():
    criteria = """
### FORMATO DE RESPOSTA OBRIGATÓRIO:

Para cada resposta avaliada, você deve responder EXATAMENTE no seguinte formato JSON:

```json
{
  "answer": "[resposta exata analisada]",
    "score": [1-5],
    "explanation": "[explicação detalhada da pontuação de completude]",
    "criteria": "answer_completeness",
  "overall_feedback": "[síntese geral da avaliação e sugestões de melhoria]"
}
```

### EXEMPLOS DE AVALIAÇÃO:

**Exemplo 1 - Resposta Completa:**
Contexto: "O ciclo da água possui quatro etapas principais: evaporação, condensação, precipitação e escoamento."
Pergunta: "Quais são as etapas do ciclo da água?"
Resposta: "Evaporação, condensação, precipitação e escoamento."

```json
{
  "answer": "Evaporação, condensação, precipitação e escoamento.",
    "score": 5,
    "explanation": "A resposta está completa, incluindo todas as quatro etapas principais mencionadas no contexto.",
    "criteria": "answer_completeness",
  "overall_feedback": "Resposta exemplar que fornece todas as informações necessárias de forma completa."
}
```

**Exemplo 2 - Resposta Incompleta:**
Contexto: "O ciclo da água possui quatro etapas principais: evaporação, condensação, precipitação e escoamento."
Pergunta: "Quais são as etapas do ciclo da água?"
Resposta: "Evaporação e precipitação."

```json
{
  "answer": "Evaporação e precipitação.",
    "score": 2,
    "explanation": "A resposta está incompleta, mencionando apenas 2 das 4 etapas principais do ciclo da água. Faltam condensação e escoamento.",
    "criteria": "answer_completeness",
  "overall_feedback": "Resposta parcial que omite informações importantes. Deveria incluir todas as quatro etapas mencionadas no contexto."
}
```

#### COMPLETUDE DA RESPOSTA (1-5)
Avalie se a resposta inclui todas as informações necessárias para responder adequadamente à pergunta.

**Aspectos a considerar:**
- Inclusão de todos os elementos solicitados
- Abrangência adequada da resposta
- Ausência de omissões importantes
- Nível de detalhe apropriado para a pergunta
- Cobertura completa do tópico questionado
    """
    
    def __init__(self):
        self.prompt = prompt.format(criteria=self.criteria)

    def get_prompt(self):
        return self.prompt