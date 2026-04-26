The router helper decides whether a question should go to knowledge, internet, or both.
In other words, the router splits work before answering.
Freshness cues include words like latest, current, today, or recent.
The router treats latest, current, today, and recent as hints that fresh data is needed.
If a stored-document match score is above 0.18 and no freshness cue appears, the router sends the query to the knowledge helper.
If freshness cues appear and stored evidence also exists, the router selects a hybrid path.
The final writer merges helper drafts, removes duplicate sentences, and prefers fresher internet evidence when sources disagree.
