# LinkedIn draft — research milestone post (paste-ready, updated with v2)

Posting notes: tag Shajahan Mohammed as a real mention and add him as a post collaborator. Audience: Anyone. Attach results/v2_budget_chart.png as the image. Post only on Ashwitha's go-ahead.

---

Two weeks into this research project, and the data just corrected our first headline. I love that this is how it works.

Shajahan Mohammed and I are studying a simple question: when a personalization system can only read a small part of your history, which part should it read?

Week 1, with a simple similarity ranker on MovieLens 1M, the answer looked dramatic. Reading 20 diversity-selected events beat reading the full history, and smart selection added almost 5 points for users with long histories.

Week 2, we did what reviewers would ask. We swapped in a learned SASRec sequence ranker and replicated on Amazon Reviews data.

The honest result: most of that dramatic gain was the simple ranker talking. A strong sequence model already learns to weigh history well, so the selection edge shrank from +2.46 points to +0.33. Our first "smaller memory beats bigger memory" curve even reversed on MovieLens.

But two findings survived both rankers and both datasets. Selection quality still matters at tight budgets: random memory collapses, chosen memory does not. And efficiency is real: 20 to 50 well-selected events match or beat full-history quality while reading a fraction of the events. On Amazon, 20 selected events beat the full history under both rankers.

That is now the paper: memory selection gains are ranker-dependent, and the durable win is quality per event read.

Next: training the ranker on memory-selected inputs, seed checks, and a longer-history dataset. Then the workshop draft.

Independent research on personalized AI systems, one honest experiment at a time.

Code, data protocol, and full results are public: https://github.com/ashwithabathini/long-memory-retrieval

#MachineLearning #RecommenderSystems #Research #IndependentResearch #Personalization
