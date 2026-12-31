# Publicar no GitHub (VS Code)

1. Abrir **GitHub** com a conta pessoal e iniciar sessão também no VS Code, se necessário.
2. Abrir a pasta `Previsao_Consumo_Energetico_GitHub` no VS Code.
3. Selecionar o separador **Source Control** (ícone de ramificação).
4. Clicar em **Initialize Repository**.
5. Na área de alterações, escolher **Stage All Changes** (ícone `+`).
6. Escrever a mensagem `Entrega final - projeto de Inteligencia Artificial` e carregar em **Commit**.
7. Selecionar **Publish Branch / Publish to GitHub**.
8. Escolher **Private repository** por defeito, porque o relatório inclui nome completo e número de estudante. Caso seja necessário partilhar por ligação com o professor, convidá-lo para colaborador ou tornar público apenas após confirmar o que se pretende divulgar.
9. Copiar o endereço HTTPS do repositório e verificar se aparecem o `README.md`, o código, os resultados e o PDF do relatório.

## Alternativa pelo terminal PowerShell

No diretório da pasta do projeto (após criar no site GitHub um repositório vazio, sem README):

```powershell
git init
git add .
git commit -m "Entrega final - projeto de Inteligencia Artificial"
git branch -M main
git remote add origin https://github.com/abelisfe/previsao-consumo-energetico-ia.git
git push -u origin main
```

O URL acima só existirá **depois de criares** um repositório com esse nome na tua conta `abelisfe`. Se escolheres outro nome, adapta o endereço. O GitHub pode pedir autenticação.

## Importante para a avaliação

A ligação GitHub pode facilitar a consulta e a defesa, mas **não substitui a submissão no Moodle** se o docente não tiver autorizado esse procedimento. O prazo anunciado para a entrega era **31/12/2026 às 23h59 (conforme informado pelo estudante no Moodle)**.
