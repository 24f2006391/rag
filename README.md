# RAG Colosseum service (Vercel, no dependencies)

Deploy: new GitHub repo with these files at the TOP level (api/query.py, vercel.json),
then vercel.com -> Add New Project -> import the repo -> Deploy.
Turn OFF Settings -> Deployment Protection -> Vercel Authentication.

Base URL to submit:  https://<project>.vercel.app      (POST /query is rewritten to /api/query)
Test:  curl -X POST https://<project>.vercel.app/query -H "Content-Type: application/json" -d "{\"question\":\"What port does Redis bind to?\",\"top_k\":3}"
