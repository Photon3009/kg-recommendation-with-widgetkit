import os
import json
import time
import logging

import threading
from datetime import datetime
from typing import Any
from dotenv import load_dotenv

from langchain_neo4j import Neo4jVector
from langchain_neo4j import Neo4jChatMessageHistory
from langchain_neo4j import GraphCypherQAChain
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch
from langchain.retrievers import ContextualCompressionRetriever
from langchain_community.document_transformers import EmbeddingsRedundantFilter
from langchain.retrievers.document_compressors import EmbeddingsFilter, DocumentCompressorPipeline
from langchain_text_splitters import TokenTextSplitter
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.chat_message_histories import ChatMessageHistory 
from langchain_core.callbacks import StdOutCallbackHandler, BaseCallbackHandler

# LangChain chat models
from langchain_openai import ChatOpenAI, AzureChatOpenAI
from langchain_google_vertexai import ChatVertexAI
from langchain_groq import ChatGroq
from langchain_anthropic import ChatAnthropic
from langchain_fireworks import ChatFireworks
from langchain_aws import ChatBedrock
from langchain_community.chat_models import ChatOllama

# Local imports
from src.llm import get_llm
from src.shared.common_fn import load_embedding_model
from src.shared.constants import *
load_dotenv() 

EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL')
EMBEDDING_FUNCTION , _ = load_embedding_model(EMBEDDING_MODEL) 

class SessionChatHistory:
    history_dict = {}

    @classmethod
    def get_chat_history(cls, session_id):
        """Retrieve or create chat message history for a given session ID."""
        if session_id not in cls.history_dict:
            logging.info(f"Creating new ChatMessageHistory Local for session ID: {session_id}")
            cls.history_dict[session_id] = ChatMessageHistory()
        else:
            logging.info(f"Retrieved existing ChatMessageHistory Local for session ID: {session_id}")
        return cls.history_dict[session_id]

class CustomCallback(BaseCallbackHandler):

    def __init__(self):
        self.transformed_question = None
    
    def on_llm_end(
        self,response, **kwargs: Any
    ) -> None:
        logging.info("question transformed")
        self.transformed_question = response.generations[0][0].text.strip()

def get_history_by_session_id(session_id):
    try:
        return SessionChatHistory.get_chat_history(session_id)
    except Exception as e:
        logging.error(f"Failed to get history for session ID '{session_id}': {e}")
        raise

def get_total_tokens(ai_response, llm):
    try:
        if isinstance(llm, (ChatOpenAI, AzureChatOpenAI, ChatFireworks, ChatGroq)):
            total_tokens = ai_response.response_metadata.get('token_usage', {}).get('total_tokens', 0)
        
        elif isinstance(llm, ChatVertexAI):
            total_tokens = ai_response.response_metadata.get('usage_metadata', {}).get('prompt_token_count', 0)
        
        elif isinstance(llm, ChatBedrock):
            total_tokens = ai_response.response_metadata.get('usage', {}).get('total_tokens', 0)
        
        elif isinstance(llm, ChatAnthropic):
            input_tokens = int(ai_response.response_metadata.get('usage', {}).get('input_tokens', 0))
            output_tokens = int(ai_response.response_metadata.get('usage', {}).get('output_tokens', 0))
            total_tokens = input_tokens + output_tokens
        
        elif isinstance(llm, ChatOllama):
            total_tokens = ai_response.response_metadata.get("prompt_eval_count", 0)
        
        else:
            logging.warning(f"Unrecognized language model: {type(llm)}. Returning 0 tokens.")
            total_tokens = 0

    except Exception as e:
        logging.error(f"Error retrieving total tokens: {e}")
        total_tokens = 0

    return total_tokens

def clear_chat_history(graph, session_id,local=False):
    try:
        if not local:
            history = Neo4jChatMessageHistory(
                graph=graph,
                session_id=session_id
            )
        else:
            history = get_history_by_session_id(session_id)
        
        history.clear()

        return {
            "session_id": session_id, 
            "message": "The chat history has been cleared.", 
            "user": "chatbot"
        }
    
    except Exception as e:
        logging.error(f"Error clearing chat history for session {session_id}: {e}")
        return {
            "session_id": session_id, 
            "message": "Failed to clear chat history.", 
            "user": "chatbot"
        }

def get_sources_and_chunks(sources_used, docs):
    chunkdetails_list = []
    sources_used_set = set(sources_used)
    seen_ids_and_scores = set()  

    for doc in docs:
        try:
            source = doc.metadata.get("source")
            chunkdetails = doc.metadata.get("chunkdetails", [])

            if source in sources_used_set:
                for chunkdetail in chunkdetails:
                    id = chunkdetail.get("id")
                    score = round(chunkdetail.get("score", 0), 4)

                    id_and_score = (id, score)

                    if id_and_score not in seen_ids_and_scores:
                        seen_ids_and_scores.add(id_and_score)
                        chunkdetails_list.append({**chunkdetail, "score": score})

        except Exception as e:
            logging.error(f"Error processing document: {e}")

    result = {
        'sources': sources_used,
        'chunkdetails': chunkdetails_list,
    }
    return result

def get_rag_chain(llm, system_template=CHAT_SYSTEM_TEMPLATE):
    try:
        question_answering_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_template),
                MessagesPlaceholder(variable_name="messages"),
                (
                    "human",
                    "User question: {input}"
                ),
            ]
        )

        question_answering_chain = question_answering_prompt | llm

        return question_answering_chain

    except Exception as e:
        logging.error(f"Error creating RAG chain: {e}")
        raise

def format_documents(documents, model,chat_mode_settings):
    prompt_token_cutoff = 4
    for model_names, value in CHAT_TOKEN_CUT_OFF.items():
        if model in model_names:
            prompt_token_cutoff = value
            break

    # Handle None values in query_similarity_score - treat None as 0
    sorted_documents = sorted(documents, key=lambda doc: doc.state.get("query_similarity_score", 0) or 0, reverse=True)
    sorted_documents = sorted_documents[:prompt_token_cutoff]

    formatted_docs = list()
    sources = set()
    entities = dict()
    global_communities = list()


    for doc in sorted_documents:
        try:
            source = doc.metadata.get('source', "unknown")
            sources.add(source)
            if 'entities' in doc.metadata:
                if chat_mode_settings["mode"] == CHAT_ENTITY_VECTOR_MODE:
                    entity_ids = [entry['entityids'] for entry in doc.metadata['entities'] if 'entityids' in entry]
                    entities.setdefault('entityids', set()).update(entity_ids)
                else:
                    if 'entityids' in doc.metadata['entities']:
                        entities.setdefault('entityids', set()).update(doc.metadata['entities']['entityids'])
                    if 'relationshipids' in doc.metadata['entities']:
                        entities.setdefault('relationshipids', set()).update(doc.metadata['entities']['relationshipids'])
                
            if 'communitydetails' in doc.metadata:
                existing_ids = {entry['id'] for entry in global_communities}
                new_entries = [entry for entry in doc.metadata["communitydetails"] if entry['id'] not in existing_ids]
                global_communities.extend(new_entries)

            formatted_doc = (
                "Document start\n"
                f"This Document belongs to the source {source}\n"
                f"Content: {doc.page_content}\n"
                "Document end\n"
            )
            formatted_docs.append(formatted_doc)
        
        except Exception as e:
            logging.error(f"Error formatting document: {e}")
    
    return "\n\n".join(formatted_docs), sources,entities,global_communities

def process_documents(docs, question, messages, llm, model,chat_mode_settings):
    start_time = time.time()
    
    try:
        formatted_docs, sources, entitydetails, communities = format_documents(docs, model,chat_mode_settings)
        
        rag_chain = get_rag_chain(llm=llm)
        
        ai_response = rag_chain.invoke({
            "messages": messages[:-1],
            "context": formatted_docs,
            "input": question
        })

        result = {'sources': list(), 'nodedetails': dict(), 'entities': dict()}
        node_details = {"chunkdetails":list(),"entitydetails":list(),"communitydetails":list()}
        entities = {'entityids':list(),"relationshipids":list()}

        if chat_mode_settings["mode"] == CHAT_ENTITY_VECTOR_MODE:
            node_details["entitydetails"] = entitydetails

        elif chat_mode_settings["mode"] == CHAT_GLOBAL_VECTOR_FULLTEXT_MODE:
            node_details["communitydetails"] = communities
        else:
            sources_and_chunks = get_sources_and_chunks(sources, docs)
            result['sources'] = sources_and_chunks['sources']
            node_details["chunkdetails"] = sources_and_chunks["chunkdetails"]
            entities.update(entitydetails)

        result["nodedetails"] = node_details
        result["entities"] = entities

        content = ai_response.content
        total_tokens = get_total_tokens(ai_response, llm)
        
        predict_time = time.time() - start_time
        logging.info(f"Final response predicted in {predict_time:.2f} seconds")

    except Exception as e:
        logging.error(f"Error processing documents: {e}")
        raise
    
    return content, result, total_tokens, formatted_docs

def retrieve_documents(doc_retriever, messages):

    start_time = time.time()
    try:
        handler = CustomCallback()
        docs = doc_retriever.invoke({"messages": messages},{"callbacks":[handler]})
        transformed_question = handler.transformed_question
        if transformed_question:
            logging.info(f"Transformed question : {transformed_question}")
        doc_retrieval_time = time.time() - start_time
        logging.info(f"Documents retrieved in {doc_retrieval_time:.2f} seconds")
        
    except Exception as e:
        error_message = f"Error retrieving documents: {str(e)}"
        logging.error(error_message)
        docs = None
        transformed_question = None

    
    return docs,transformed_question

def create_document_retriever_chain(llm, retriever):
    try:
        logging.info("Starting to create document retriever chain")

        query_transform_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", QUESTION_TRANSFORM_TEMPLATE),
                MessagesPlaceholder(variable_name="messages")
            ]
        )

        output_parser = StrOutputParser()

        splitter = TokenTextSplitter(chunk_size=CHAT_DOC_SPLIT_SIZE, chunk_overlap=0)

        # Use a lower similarity threshold to avoid None comparison issues
        # If documents don't have scores, EmbeddingsFilter will compute them
        embeddings_filter = EmbeddingsFilter(
            embeddings=EMBEDDING_FUNCTION,
            similarity_threshold=max(0.0, CHAT_EMBEDDING_FILTER_SCORE_THRESHOLD or 0.0)
        )

        pipeline_compressor = DocumentCompressorPipeline(
            transformers=[splitter, embeddings_filter]
        )

        compression_retriever = ContextualCompressionRetriever(
            base_compressor=pipeline_compressor, base_retriever=retriever
        )

        query_transforming_retriever_chain = RunnableBranch(
            (
                lambda x: len(x.get("messages", [])) == 1,
                (lambda x: x["messages"][-1].content) | compression_retriever,
            ),
            query_transform_prompt | llm | output_parser | compression_retriever,
        ).with_config(run_name="chat_retriever_chain")

        logging.info("Successfully created document retriever chain")
        return query_transforming_retriever_chain

    except Exception as e:
        logging.error(f"Error creating document retriever chain: {e}", exc_info=True)
        raise

def initialize_neo4j_vector(graph, chat_mode_settings):
    try:
        retrieval_query = chat_mode_settings.get("retrieval_query")
        index_name = chat_mode_settings.get("index_name")
        keyword_index = chat_mode_settings.get("keyword_index", "")
        node_label = chat_mode_settings.get("node_label")
        embedding_node_property = chat_mode_settings.get("embedding_node_property")
        text_node_properties = chat_mode_settings.get("text_node_properties")


        if not retrieval_query or not index_name:
            raise ValueError("Required settings 'retrieval_query' or 'index_name' are missing.")

        if keyword_index:
            neo_db = Neo4jVector.from_existing_graph(
                embedding=EMBEDDING_FUNCTION,
                index_name=index_name,
                retrieval_query=retrieval_query,
                graph=graph,
                search_type="hybrid",
                node_label=node_label,
                embedding_node_property=embedding_node_property,
                text_node_properties=text_node_properties,
                keyword_index_name=keyword_index
            )
            logging.info(f"Successfully retrieved Neo4jVector Fulltext index '{index_name}' and keyword index '{keyword_index}'")
        else:
            neo_db = Neo4jVector.from_existing_graph(
                embedding=EMBEDDING_FUNCTION,
                index_name=index_name,
                retrieval_query=retrieval_query,
                graph=graph,
                node_label=node_label,
                embedding_node_property=embedding_node_property,
                text_node_properties=text_node_properties
            )
            logging.info(f"Successfully retrieved Neo4jVector index '{index_name}'")
    except Exception as e:
        index_name = chat_mode_settings.get("index_name")
        logging.error(f"Error retrieving Neo4jVector index {index_name} : {e}")
        raise
    return neo_db

def create_retriever(neo_db, document_names, chat_mode_settings,search_k, score_threshold,ef_ratio):
    if document_names and chat_mode_settings["document_filter"]:
        retriever = neo_db.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                'top_k': search_k,
                'effective_search_ratio': ef_ratio,
                'score_threshold': score_threshold,
                'filter': {'fileName': {'$in': document_names}}
            }
        )
        logging.info(f"Successfully created retriever with search_k={search_k}, score_threshold={score_threshold} for documents {document_names}")
    else:
        retriever = neo_db.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={'top_k': search_k,'effective_search_ratio': ef_ratio, 'score_threshold': score_threshold}
        )
        logging.info(f"Successfully created retriever with search_k={search_k}, score_threshold={score_threshold}")
    return retriever

def get_neo4j_retriever(graph, document_names,chat_mode_settings, score_threshold=CHAT_SEARCH_KWARG_SCORE_THRESHOLD):
    try:

        neo_db = initialize_neo4j_vector(graph, chat_mode_settings)
        # document_names= list(map(str.strip, json.loads(document_names)))
        search_k = chat_mode_settings["top_k"]
        ef_ratio = int(os.getenv("EFFECTIVE_SEARCH_RATIO", "2")) if os.getenv("EFFECTIVE_SEARCH_RATIO", "2").isdigit() else 2
        retriever = create_retriever(neo_db, document_names,chat_mode_settings, search_k, score_threshold,ef_ratio)
        return retriever
    except Exception as e:
        index_name = chat_mode_settings.get("index_name")
        logging.error(f"Error retrieving Neo4jVector index  {index_name} or creating retriever: {e}")
        raise Exception(f"An error occurred while retrieving the Neo4jVector index or creating the retriever. Please drop and create a new vector index '{index_name}': {e}") from e 


def setup_chat(model, graph, document_names, chat_mode_settings):
    start_time = time.time()
    try:
        if model == "diffbot":
            model = os.getenv('DEFAULT_DIFFBOT_CHAT_MODEL')
        
        llm, model_name = get_llm(model=model)
        logging.info(f"Model called in chat: {model} (version: {model_name})")

        retriever = get_neo4j_retriever(graph=graph, chat_mode_settings=chat_mode_settings, document_names=document_names)
        doc_retriever = create_document_retriever_chain(llm, retriever)
        
        chat_setup_time = time.time() - start_time
        logging.info(f"Chat setup completed in {chat_setup_time:.2f} seconds")
        
    except Exception as e:
        logging.error(f"Error during chat setup: {e}", exc_info=True)
        raise
    
    return llm, doc_retriever, model_name

def process_chat_response(messages, history, question, model, graph, document_names, chat_mode_settings):
    try:
        llm, doc_retriever, model_version = setup_chat(model, graph, document_names, chat_mode_settings)
        
        docs,transformed_question = retrieve_documents(doc_retriever, messages)  

        if docs:
            content, result, total_tokens,formatted_docs = process_documents(docs, question, messages, llm, model, chat_mode_settings)
        else:
            content = "I couldn't find any relevant documents to answer your question."
            result = {"sources": list(), "nodedetails": list(), "entities": list()}
            total_tokens = 0
            formatted_docs = ""
        
        ai_response = AIMessage(content=content)
        messages.append(ai_response)

        summarization_thread = threading.Thread(target=summarize_and_log, args=(history, messages, llm))
        summarization_thread.start()
        logging.info("Summarization thread started.")
        # summarize_and_log(history, messages, llm)
        metric_details = {"question":question,"contexts":formatted_docs,"answer":content}
        return {
            "session_id": "",  
            "message": content,
            "info": {
                # "metrics" : metrics,
                "sources": result["sources"],
                "model": model_version,
                "nodedetails": result["nodedetails"],
                "total_tokens": total_tokens,
                "response_time": 0,
                "mode": chat_mode_settings["mode"],
                "entities": result["entities"],
                "metric_details": metric_details,
            },
            
            "user": "chatbot"
        }
    
    except Exception as e:
        logging.exception(f"Error processing chat response at {datetime.now()}: {str(e)}")
        return {
            "session_id": "",
            "message": "Something went wrong",
            "info": {
                "metrics" : [],
                "sources": [],
                "nodedetails": [],
                "total_tokens": 0,
                "response_time": 0,
                "error": f"{type(e).__name__}: {str(e)}",
                "mode": chat_mode_settings["mode"],
                "entities": [],
                "metric_details": {},
            },
            "user": "chatbot"
        }

def summarize_and_log(history, stored_messages, llm):
    logging.info("Starting summarization in a separate thread.")
    if not stored_messages:
        logging.info("No messages to summarize.")
        return False

    try:
        start_time = time.time()

        summarization_prompt = ChatPromptTemplate.from_messages(
            [
                MessagesPlaceholder(variable_name="chat_history"),
                (
                    "human",
                    "Summarize the above chat messages into a concise message, focusing on key points and relevant details that could be useful for future conversations. Exclude all introductions and extraneous information."
                ),
            ]
        )
        summarization_chain = summarization_prompt | llm

        summary_message = summarization_chain.invoke({"chat_history": stored_messages})

        with threading.Lock():
            history.clear()
            history.add_user_message("Our current conversation summary till now")
            history.add_message(summary_message)

        history_summarized_time = time.time() - start_time
        logging.info(f"Chat History summarized in {history_summarized_time:.2f} seconds")

        return True

    except Exception as e:
        logging.error(f"An error occurred while summarizing messages: {e}", exc_info=True)
        return False 
    
def create_graph_chain(model, graph):
    try:
        logging.info(f"Graph QA Chain using LLM model: {model}")

        cypher_llm,model_name = get_llm(model)
        qa_llm,model_name = get_llm(model)

        # Refresh the graph schema to ensure it knows about our nodes and relationships
        try:
            graph.refresh_schema()
            logging.info(f"Graph schema refreshed: {graph.schema}")
        except Exception as schema_err:
            logging.warning(f"Could not refresh graph schema: {schema_err}")

        # Custom Cypher prompt template for candidate/job KG
        from langchain.prompts import PromptTemplate

        cypher_generation_template = """You are an expert Neo4j Cypher query generator for a candidate recruitment knowledge graph.

The database schema includes these node types and relationships:
- Candidate nodes: properties include name, email, phone, currentRole, location, totalExperienceMonths, fulltimeExperienceMonths
- Job nodes: properties include title, company, location, minExperienceMonths, description
- Skill nodes: properties include name (stored as "Flutter", "Python", "React", etc.)
- Company nodes: properties include name
- Institution nodes: properties include name (e.g., "IIT Delhi", "IIT Bombay")
- JobRole nodes: properties include name
- Location nodes: properties include name, type (City, State, Country)
- Degree nodes: properties include name
- Certification nodes: properties include name

Key relationships:
- (Candidate)-[:HAS_SKILL]->(Skill)
- (Candidate)-[:WORKED_AT]->(Company)
- (Candidate)-[:STUDIED_AT]->(Institution)
- (Candidate)-[:HAS_ROLE]->(JobRole)
- (Candidate)-[:LOCATED_IN]->(City:Location)
- (City:Location)-[:IN_STATE]->(State:Location)
- (City:Location)-[:IN_COUNTRY]->(Country:Location)
- (State:Location)-[:IN_COUNTRY]->(Country:Location)
- (Candidate)-[:HAS_DEGREE]->(Degree)
- (Candidate)-[:HAS_CERTIFICATION]->(Certification)
- (Job)-[:REQUIRES_SKILL]->(Skill)
- (Job)-[:LOCATED_IN]->(Location)

CRITICAL Cypher tips for ALL queries:
1. ALWAYS use case-insensitive matching with toLower() for ALL text comparisons
   - Skills: WHERE toLower(s.name) CONTAINS toLower('flutter')
   - Institutions: WHERE toLower(i.name) CONTAINS toLower('iit')
   - Companies: WHERE toLower(comp.name) CONTAINS toLower('google')
   - Locations: WHERE toLower(l.name) CONTAINS toLower('mumbai')

2. For partial string matching use CONTAINS (not exact match):
   - Good: WHERE toLower(i.name) CONTAINS toLower('engineering')
   - Bad: WHERE i.name = 'Institute of Engineering' (too strict, will miss variations)
   - Institution names can be long and have variations, so CONTAINS is critical

3. BE FLEXIBLE - extract only KEY TERMS from user queries, use broad matching:
   - User: "Front End Developer" → Query: WHERE (toLower(jr.name) CONTAINS 'frontend' OR toLower(jr.name) CONTAINS 'front end' OR toLower(jr.name) CONTAINS 'front-end')
   - User: "B.Tech" or "Bachelor in Technology" → Query: WHERE (toLower(d.name) CONTAINS 'bachelor' OR toLower(d.name) CONTAINS 'b.tech' OR toLower(d.name) CONTAINS 'btech')
   - User: "Institute of Engineering and Technology, Lucknow" → Query: WHERE toLower(i.name) CONTAINS 'engineering' AND toLower(i.name) CONTAINS 'lucknow'
   - Don't require ALL words from user input - extract 2-3 key identifying terms

4. ALWAYS use DISTINCT when returning candidates to avoid duplicates
   - Good: RETURN DISTINCT c.name, c.currentRole, c.email
   - Bad: RETURN c.name, c.currentRole (will return duplicate rows if candidate has multiple skills)

5. ALWAYS use AS aliases in RETURN to create consistent field names (without node prefix)
   - Good: RETURN DISTINCT c.name AS name, c.email AS email, c.phone AS phone
   - Bad: RETURN DISTINCT c.name, c.email (returns 'c.name' as key instead of 'name')
   - This ensures the widget renderer can consistently extract fields

6. Always return ALL meaningful properties: id, name, email, phone, currentRole, totalExperienceMonths, location
   - MUST include candidate ID: c.id AS id (this is critical for frontend operations)
   - Even if not mentioned in query, return all fields for proper widget rendering
   - For location: If you're already matching a Location node (city), return city.name AS location
   - For location: If you're NOT matching Location (e.g., skill/degree queries), use OPTIONAL MATCH to get city:
     OPTIONAL MATCH (c)-[:LOCATED_IN]->(city:Location)
     RETURN c.id AS id, ... city.name AS location

7. Use ORDER BY totalExperienceMonths DESC to show most experienced candidates first

8. Use appropriate LIMIT based on query context:
   - If user asks for "all" or doesn't specify: use LIMIT 50
   - If user specifies a number (e.g., "top 5"): use that number
   - Default: LIMIT 50 for comprehensive results

9. For multiple conditions, use multiple MATCH patterns or WHERE conditions with OR/AND

Example queries:
Q: "candidates with Flutter skills"
A: MATCH (c:Candidate)-[:HAS_SKILL]->(s:Skill)
WHERE toLower(s.name) CONTAINS toLower('flutter')
OPTIONAL MATCH (c)-[:LOCATED_IN]->(city:Location)
RETURN DISTINCT c.id AS id, c.name AS name, c.email AS email, c.phone AS phone, c.currentRole AS currentRole, c.totalExperienceMonths AS totalExperienceMonths, city.name AS location
ORDER BY c.totalExperienceMonths DESC LIMIT 50

Q: "candidates who know Python and React"
A: MATCH (c:Candidate)-[:HAS_SKILL]->(s1:Skill), (c)-[:HAS_SKILL]->(s2:Skill)
WHERE toLower(s1.name) CONTAINS toLower('python') AND toLower(s2.name) CONTAINS toLower('react')
OPTIONAL MATCH (c)-[:LOCATED_IN]->(city:Location)
RETURN DISTINCT c.id AS id, c.name AS name, c.email AS email, c.phone AS phone, c.currentRole AS currentRole, c.totalExperienceMonths AS totalExperienceMonths, city.name AS location
ORDER BY c.totalExperienceMonths DESC LIMIT 50

Q: "two candidates with most similar skills"
A: MATCH (c1:Candidate)-[:HAS_SKILL]->(s:Skill)<-[:HAS_SKILL]-(c2:Candidate)
WHERE id(c1) < id(c2)
WITH c1, c2, count(DISTINCT s) as sharedSkills
ORDER BY sharedSkills DESC LIMIT 1
UNWIND [c1, c2] AS candidate
OPTIONAL MATCH (candidate)-[:LOCATED_IN]->(city:Location)
RETURN DISTINCT candidate.id AS id, candidate.name AS name, candidate.email AS email, candidate.phone AS phone, candidate.currentRole AS currentRole, candidate.totalExperienceMonths AS totalExperienceMonths, city.name AS location

Q: "candidates from Institute of Engineering and Technology, Lucknow"
A: MATCH (c:Candidate)-[:STUDIED_AT]->(i:Institution)
WHERE toLower(i.name) CONTAINS toLower('institute of engineering') AND toLower(i.name) CONTAINS toLower('lucknow')
OPTIONAL MATCH (c)-[:LOCATED_IN]->(city:Location)
RETURN DISTINCT c.id AS id, c.name AS name, c.email AS email, c.phone AS phone, c.currentRole AS currentRole, c.totalExperienceMonths AS totalExperienceMonths, city.name AS location
ORDER BY c.totalExperienceMonths DESC LIMIT 50

Q: "candidates from IIT colleges"
A: MATCH (c:Candidate)-[:STUDIED_AT]->(i:Institution)
WHERE toLower(i.name) CONTAINS toLower('iit')
OPTIONAL MATCH (c)-[:LOCATED_IN]->(city:Location)
RETURN DISTINCT c.id AS id, c.name AS name, c.email AS email, c.phone AS phone, c.currentRole AS currentRole, c.totalExperienceMonths AS totalExperienceMonths, city.name AS location
ORDER BY c.totalExperienceMonths DESC LIMIT 50

Q: "candidates who are Front End Developers"
A: MATCH (c:Candidate)-[:HAS_ROLE]->(jr:JobRole)
WHERE toLower(jr.name) CONTAINS 'frontend' OR toLower(jr.name) CONTAINS 'front end' OR toLower(jr.name) CONTAINS 'front-end'
OPTIONAL MATCH (c)-[:LOCATED_IN]->(city:Location)
RETURN DISTINCT c.id AS id, c.name AS name, c.email AS email, c.phone AS phone, c.currentRole AS currentRole, c.totalExperienceMonths AS totalExperienceMonths, city.name AS location
ORDER BY c.totalExperienceMonths DESC LIMIT 50

Q: "candidates with B.Tech or Bachelor's degree"
A: MATCH (c:Candidate)-[:HAS_DEGREE]->(d:Degree)
WHERE toLower(d.name) CONTAINS 'bachelor' OR toLower(d.name) CONTAINS 'b.tech' OR toLower(d.name) CONTAINS 'btech' OR toLower(d.name) CONTAINS 'b tech'
OPTIONAL MATCH (c)-[:LOCATED_IN]->(city:Location)
RETURN DISTINCT c.id AS id, c.name AS name, c.email AS email, c.phone AS phone, c.currentRole AS currentRole, c.totalExperienceMonths AS totalExperienceMonths, city.name AS location
ORDER BY c.totalExperienceMonths DESC LIMIT 50

Q: "candidates from Uttar Pradesh" (state-level query)
A: MATCH (c:Candidate)-[:LOCATED_IN]->(city:Location)-[:IN_STATE]->(state:Location)
WHERE toLower(state.name) CONTAINS toLower('uttar pradesh')
RETURN DISTINCT c.id AS id, c.name AS name, c.email AS email, c.phone AS phone, c.currentRole AS currentRole, c.totalExperienceMonths AS totalExperienceMonths, city.name AS location
ORDER BY c.totalExperienceMonths DESC LIMIT 50

Q: "candidates from Mumbai" (city-level query)
A: MATCH (c:Candidate)-[:LOCATED_IN]->(city:Location)
WHERE toLower(city.name) CONTAINS toLower('mumbai')
RETURN DISTINCT c.id AS id, c.name AS name, c.email AS email, c.phone AS phone, c.currentRole AS currentRole, c.totalExperienceMonths AS totalExperienceMonths, city.name AS location
ORDER BY c.totalExperienceMonths DESC LIMIT 50

Q: "candidates from India" (country-level query)
A: MATCH (c:Candidate)-[:LOCATED_IN]->(city:Location)-[:IN_COUNTRY]->(country:Location)
WHERE toLower(country.name) CONTAINS toLower('india')
RETURN DISTINCT c.id AS id, c.name AS name, c.email AS email, c.phone AS phone, c.currentRole AS currentRole, c.totalExperienceMonths AS totalExperienceMonths, city.name AS location
ORDER BY c.totalExperienceMonths DESC LIMIT 50

Q: "how is Devansh Rathee related to Shivam Verma" (finding connections between candidates)
A: MATCH (c1:Candidate), (c2:Candidate)
WHERE toLower(c1.name) CONTAINS toLower('devansh') AND toLower(c1.name) CONTAINS toLower('rathee')
  AND toLower(c2.name) CONTAINS toLower('shivam') AND toLower(c2.name) CONTAINS toLower('verma')
WITH c1, c2
MATCH (c1)-[:HAS_SKILL]->(skill:Skill)<-[:HAS_SKILL]-(c2)
WITH c1, c2, collect(DISTINCT skill.name) as sharedSkills
OPTIONAL MATCH (c1)-[:WORKED_AT]->(company:Company)<-[:WORKED_AT]-(c2)
WITH c1, c2, sharedSkills, collect(DISTINCT company.name) as sharedCompanies
OPTIONAL MATCH (c1)-[:STUDIED_AT]->(institution:Institution)<-[:STUDIED_AT]-(c2)
WITH c1, c2, sharedSkills, sharedCompanies, collect(DISTINCT institution.name) as sharedInstitutions
OPTIONAL MATCH (c1)-[:LOCATED_IN]->(city1:Location), (c2)-[:LOCATED_IN]->(city2:Location)
RETURN c1.name AS candidate1, c2.name AS candidate2,
       size(sharedSkills) AS skillCount, sharedSkills,
       size(sharedCompanies) AS companyCount, sharedCompanies,
       size(sharedInstitutions) AS institutionCount, sharedInstitutions,
       city1.name AS location1, city2.name AS location2

Schema:
{schema}

Question: {question}

Return ONLY the Cypher query without any markdown formatting, code blocks, or explanations. Do not use ```cypher or any other formatting."""

        cypher_prompt = PromptTemplate(
            template=cypher_generation_template,
            input_variables=["schema", "question"]
        )

        # Custom QA prompt to format the database results into natural language
        qa_generation_template = """You are an assistant helping with candidate recruitment queries.

Given the following user question and the results from a database query, provide a helpful and natural answer.

CRITICAL FORMATTING REQUIREMENTS:
When presenting candidate information, you MUST ALWAYS include these fields in this exact format:

**Candidate Name**: [Full Name]
**Email**: [email@example.com or "Not available"]
**Phone**: [phone number or "Not available"]
**Current Role**: [role or "Not specified"]
**Experience**: [X years/months or "Less than a year"]
**Location**: [location or "Not specified"]

Even if a field is missing from the database results, you MUST include the field with "Not available" or "Not specified".

Example format:
**Candidate Name**: John Doe
**Email**: john@example.com
**Phone**: +91-1234567890
**Current Role**: Software Engineer
**Experience**: 2 years
**Location**: Mumbai

If multiple candidates are found, list each one in this format separated by a blank line.

If no results are found (context is empty), say "I couldn't find any candidates matching your criteria."

Never say "I don't know" if there is actual data in the context.

Question: {question}

Database Results: {context}

Answer:"""

        qa_prompt = PromptTemplate(
            template=qa_generation_template,
            input_variables=["question", "context"]
        )

        graph_chain = GraphCypherQAChain.from_llm(
            cypher_llm=cypher_llm,
            qa_llm=qa_llm,
            validate_cypher=True,
            graph=graph,
            verbose=True,  # Enable verbose to see generated queries
            allow_dangerous_requests=True,
            return_intermediate_steps=True,
            top_k=10,  # Increased to get more results
            cypher_prompt=cypher_prompt,
            qa_prompt=qa_prompt
        )

        logging.info("GraphCypherQAChain instance created successfully.")
        return graph_chain,qa_llm,model_name

    except Exception as e:
        logging.error(f"An error occurred while creating the GraphCypherQAChain instance. : {e}")
        raise 

def get_graph_response(graph_chain, question):
    try:
        cypher_res = graph_chain.invoke({"query": question})

        response = cypher_res.get("result", "")
        cypher_query = ""
        context = []

        # Extract Cypher query and context from intermediate steps
        for step in cypher_res.get("intermediate_steps", []):
            if "query" in step:
                cypher_string = step["query"]
                # Clean up the Cypher query - remove markdown code block formatting
                cypher_query = cypher_string.replace("```cypher", "").replace("```", "").replace("cypher\n", "").strip()
            elif "context" in step:
                context = step["context"]

        # Log the response for debugging
        logging.info(f"Graph response: {response[:200] if response else 'Empty response'}")
        logging.info(f"Cypher query: {cypher_query[:200] if cypher_query else 'No query'}")
        logging.info(f"Context count: {len(context) if context else 0}")

        # If response is empty or "I don't know", but we have context, generate a better response
        if (not response or response.lower() in ["i don't know", "i don't know.", "i do not know"]) and context:
            logging.warning("Empty or 'I don't know' response despite having context. Using context directly.")
            # Format the context into a readable response
            if len(context) > 0:
                response = f"I found {len(context)} result(s) from the database:\n\n"
                for i, item in enumerate(context[:10], 1):  # Limit to 10 results
                    response += f"{i}. {item}\n"

        return {
            "response": response if response else "I couldn't find any relevant information.",
            "cypher_query": cypher_query,
            "context": context,
            "structured_data": context  # Return raw context for widget rendering
        }

    except Exception as e:
        logging.error(f"An error occurred while getting the graph response: {e}", exc_info=True)
        return {
            "response": f"An error occurred: {str(e)}",
            "cypher_query": "",
            "context": []
        }

def process_graph_response(model, graph, question, messages, history):
    try:
        graph_chain, qa_llm, model_version = create_graph_chain(model, graph)
        
        graph_response = get_graph_response(graph_chain, question)
        
        ai_response_content = graph_response.get("response", "Something went wrong")
        ai_response = AIMessage(content=ai_response_content)
        
        messages.append(ai_response)
        # summarize_and_log(history, messages, qa_llm)
        summarization_thread = threading.Thread(target=summarize_and_log, args=(history, messages, qa_llm))
        summarization_thread.start()
        logging.info("Summarization thread started.")
        metric_details = {"question":question,"contexts":graph_response.get("context", ""),"answer":ai_response_content}
        result = {
            "session_id": "",
            "message": ai_response_content,
            "info": {
                "model": model_version,
                "cypher_query": graph_response.get("cypher_query", ""),
                "context": graph_response.get("context", ""),
                "structured_data": graph_response.get("structured_data", []),  # Include structured data
                "mode": "graph",
                "response_time": 0,
                "metric_details": metric_details,
            },
            "user": "chatbot"
        }

        return result
    
    except Exception as e:
        logging.exception(f"Error processing graph response at {datetime.now()}: {str(e)}")
        return {
            "session_id": "",  
            "message": "Something went wrong",
            "info": {
                "model": model_version,
                "cypher_query": "",
                "context": "",
                "mode": "graph",
                "response_time": 0,
                "error": f"{type(e).__name__}: {str(e)}"
            },
            "user": "chatbot"
        }

def create_neo4j_chat_message_history(graph, session_id, write_access=True):
    """
    Creates and returns a Neo4jChatMessageHistory instance.

    """
    try:
        if write_access: 
            history = Neo4jChatMessageHistory(
                graph=graph,
                session_id=session_id
            )
            return history
        
        history = get_history_by_session_id(session_id)
        return history

    except Exception as e:
        logging.error(f"Error creating Neo4jChatMessageHistory: {e}")
        raise 

def get_chat_mode_settings(mode,settings_map=CHAT_MODE_CONFIG_MAP):
    default_settings = settings_map[CHAT_DEFAULT_MODE]
    try:
        chat_mode_settings = settings_map.get(mode, default_settings)
        chat_mode_settings["mode"] = mode
        
        logging.info(f"Chat mode settings: {chat_mode_settings}")
    
    except Exception as e:
        logging.error(f"Unexpected error: {e}", exc_info=True)
        raise

    return chat_mode_settings
    
def QA_RAG(graph,model, question, document_names, session_id, mode, write_access=True):
    logging.info(f"Chat Mode: {mode}")

    history = create_neo4j_chat_message_history(graph, session_id, write_access)
    messages = history.messages

    user_question = HumanMessage(content=question)
    messages.append(user_question)

    if mode == CHAT_GRAPH_MODE:
        result = process_graph_response(model, graph, question, messages, history)
    else:
        chat_mode_settings = get_chat_mode_settings(mode=mode)
        document_names= list(map(str.strip, json.loads(document_names)))
        if document_names and not chat_mode_settings["document_filter"]:
            result =  {
                "session_id": "",  
                "message": "Please deselect all documents in the table before using this chat mode",
                "info": {
                    "sources": [],
                    "model": "",
                    "nodedetails": [],
                    "total_tokens": 0,
                    "response_time": 0,
                    "mode": chat_mode_settings["mode"],
                    "entities": [],
                    "metric_details": [],
                },
                "user": "chatbot"
            }
        else:
            result = process_chat_response(messages,history, question, model, graph, document_names,chat_mode_settings)

    result["session_id"] = session_id
    
    return result