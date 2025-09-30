import os
from git import Repo
from dotenv import load_dotenv

from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.memory import ConversationSummaryMemory
from langchain.chains import ConversationalRetrievalChain

# Load environment variables
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Repo details
repo_url = "https://github.com/entbappy/End-to-End-medical-chatbot-generative-ai"
clone_dir = "./temp_repo"


def clone_repo(repo_url: str, clone_dir: str):
    """Clone the GitHub repo if not already present."""
    if not os.path.exists(clone_dir):
        os.makedirs(clone_dir, exist_ok=True)
        Repo.clone_from(repo_url, clone_dir)
        print(f"Cloned repository from {repo_url} to {clone_dir}")
    else:
        print(f"Repository already exists at {clone_dir}")


def load_and_split_documents(clone_dir: str):
    """Load Python files from repo and split into documents."""
    loader = GenericLoader.from_filesystem(
        path=clone_dir,
        glob="**/*.py",
        parser=LanguageParser(language="python"),
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} documents.")
    return documents


def document_splitter(documents):
    """Split documents into manageable chunks."""
    text_splitter = RecursiveCharacterTextSplitter.from_language(
        language="python",
        chunk_size=500,
        chunk_overlap=50,
    )
    texts = text_splitter.split_documents(documents)
    print(f"Split into {len(texts)} chunks.")
    return texts


def create_vector_store(documents):
    """Create and persist a Chroma vector store."""
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
    vector_store = Chroma.from_documents(
        documents,
        embedding=embeddings,
        collection_name="codebase"
    )
    print("Created vector store.")
    return vector_store


def create_qa_chain(vector_store):
    """Create a conversational retrieval QA chain."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=openai_api_key)
    memory = ConversationSummaryMemory(llm=llm, max_token_limit=500)

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(),
        # memory=memory
    )
    print("Created QA chain.")
    return qa_chain


def test():
    """Run interactive Q&A with repo content."""
    print("Starting the process...")
    clone_repo(repo_url, clone_dir)
    documents = load_and_split_documents(clone_dir)
    texts = document_splitter(documents)
    vector_store = create_vector_store(texts)
    qa_chain = create_qa_chain(vector_store)

    print("Vector store details: START")
    print(vector_store._collection.count())  # Number of vectors stored

    results = vector_store.similarity_search("test query", k=2)
    print(f"Retrieved {len(results)} results")
    print("Vector store details: END")

    print("Input keys:")
    print(qa_chain.input_keys)
    print("Output keys:")
    print(qa_chain.output_keys)
    chat_history = []
    while True:
        query = input("Enter your question (or 'exit' to quit): ")
        if query.lower() == "exit":
            break
        result = qa_chain.invoke({"question": query, "chat_history": chat_history})
        print(f"Answer: {result['answer']}")


if __name__ == "__main__":
    test()
