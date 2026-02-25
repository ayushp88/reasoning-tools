from ddgs import DDGS
import requests

def get_html_content(url):
    try:
        # Send an HTTP GET request to the URL
        response = requests.get(url)

        # Check if the request was successful
        response.raise_for_status()

        # Return the HTML content as a string
        return response.text

    except requests.exceptions.RequestException as e:
        print(f"An error occurred: {e}")
        return None

def search_text(text):
    try:
        results = DDGS().text(text, max_results=10)
        text = ""
        for result in results:
            text += "\n" + result["body"]

        if results:
            return f"\n[SEARCH TOOL OBSERVATION] -- Query: {text} || Result: {text}"
    except Exception as e:
        print(f"Tool Error: {e}")
    return "\n[SEARCH TOOL OBSERVATION]: Could not retrieve info.\n"
