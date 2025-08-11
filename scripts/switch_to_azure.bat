@echo off
REM Switch to Azure OpenAI provider for testing

echo Setting environment to Azure OpenAI...

set LLM_PROVIDER=azure
set AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
set AZURE_OPENAI_API_KEY=your-api-key-here
set AZURE_API_VERSION=2024-02-01
set CHAT_MODEL=gpt-4o-mini
set AZURE_EMBED_DEPLOYMENT=text-embedding-3-small

echo.
echo Environment variables set:
echo   LLM_PROVIDER=%LLM_PROVIDER%
echo   AZURE_OPENAI_ENDPOINT=%AZURE_OPENAI_ENDPOINT%
echo   CHAT_MODEL=%CHAT_MODEL%
echo.
echo Note: Replace the API key and endpoint with your actual values.
echo.
echo You can now run:
echo   python main_langgraph.py interactive
echo   python main_langgraph.py ask "your question"
echo.