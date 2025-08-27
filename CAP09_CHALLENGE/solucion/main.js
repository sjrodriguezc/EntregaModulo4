// Paso 1: Importar los módulos necesarios y configurar dotenv para las variables de entorno.
import "dotenv/config";
import { RecursiveUrlLoader } from "@langchain/community/document_loaders/web/recursive_url";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { RunnablePassthrough, RunnableSequence, RunnableWithMessageHistory } from "@langchain/core/runnables";
import { ChatGroq } from "@langchain/groq";
import { compile } from "html-to-text";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import { ChatMessageHistory } from "langchain/stores/message/in_memory";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import readline from "readline";
import { v4 as uuidv4 } from 'uuid';

// --- CONFIGURACIÓN ---

// Usamos Groq para el modelo de chat por su alta velocidad, ideal para respuestas en tiempo real.
// El modelo Llama3 de 8 mil millones de parámetros es un buen balance entre velocidad y capacidad.
const model = new ChatGroq({ model: "llama3-8b-8192" });
// Usamos Google Gemini para los embeddings, como solicitaste.
const embeddings = new GoogleGenerativeAIEmbeddings({ model: "embedding-001" });
const parser = new StringOutputParser();

// Extractor de texto para los cargadores de documentos. Convierte el HTML a texto plano.
const compiledConvert = compile({ wordwrap: 130 });

// Configuración de los cargadores de documentos para las fuentes de noticias.
// maxDepth: 2 significa que seguirá los enlaces hasta 2 niveles de profundidad.
// excludeDirs: previene que el scraper entre en rutas no deseadas como APIs.
const cnnLoader = new RecursiveUrlLoader("https://cnnespanol.cnn.com/lite/news?sort=latest", {
  extractor: compiledConvert,
  maxDepth: 2,
  excludeDirs: ["/lite/api/"],
});
const cbcLoader = new RecursiveUrlLoader("https://www.cbc.ca/lite/news?sort=latest", {
  extractor: compiledConvert,
  maxDepth: 2,
  excludeDirs: ["/lite/api/"],
});

// --- CADENA DE CLASIFICACIÓN ---
// Esta cadena determina si la pregunta del usuario es sobre 'news' o 'general'.
// La plantilla es clara y le pide al modelo una respuesta concisa.
const classificationPrompt = ChatPromptTemplate.fromTemplate(
  `Classify the following question as 'news' or 'general'. Only respond with one of these words.\nQuestion: {question}`
);
const classificationChain = RunnableSequence.from([
  classificationPrompt,
  model,
  parser
]);

// Setup retrieval and response chains for news
/**
 * Configura y devuelve la cadena de RAG (Retrieval-Augmented Generation) para las noticias.
 * Carga, divide y almacena en un vector store en memoria los documentos de las fuentes de noticias.
 */
async function createNewsChain() {
  try {
    console.log("Loading news articles...");

    console.log("-> Fetching from CNN...");
    const cnnDocs = await cnnLoader.load();
    console.log(`-> Fetched ${cnnDocs.length} documents from CNN.`);

    console.log("-> Fetching from CBC...");
    const cbcDocs = await cbcLoader.load();
    console.log(`-> Fetched ${cbcDocs.length} documents from CBC.`);

    const allDocs = cnnDocs.concat(cbcDocs);
    console.log(`Loaded ${allDocs.length} documents in total.`);
    
    // Filtramos documentos vacíos que no aportan información.
    const docs = allDocs.filter(item => item.pageContent.trim() !== "");
    
    // Dividimos los documentos en trozos más pequeños (chunks) para que el modelo los pueda procesar.
    const textSplitter = new RecursiveCharacterTextSplitter({
      chunkSize: 1000,
      chunkOverlap: 200,
    });
    const allSplits = await textSplitter.splitDocuments(docs);
    
    // Creamos un vector store en memoria a partir de los documentos divididos y los embeddings.
    console.log("Creating vector store...");
    const vectorStore = await MemoryVectorStore.fromDocuments(allSplits, embeddings);
    
    // El retriever se encarga de buscar los documentos más relevantes a la pregunta del usuario.
    const vectorStoreRetriever = vectorStore.asRetriever();
    
    // Plantilla del sistema para la cadena de noticias. Instruye al LLM sobre cómo usar el contexto.
    const SYSTEM_TEMPLATE = `Use the following pieces of context to answer the question at the end.
                            If you don't know the answer, just say that you don't know, don't try to make up an answer.
                            ----------------
                            {context}`;
    
    const newsPrompt = ChatPromptTemplate.fromMessages([
      ["system", SYSTEM_TEMPLATE],
      new MessagesPlaceholder("chat_history"), // Placeholder para el historial de chat
      ["human", "{question}"],
    ]);
    
    // Función para formatear los documentos recuperados en una sola cadena de texto.
    const formatDocumentsAsString = (documents) => {
      return documents.map((document) => document.pageContent).join("\n\n");
    };
    
    // Construimos la cadena de RAG usando LCEL.
    // Esta cadena ahora espera un objeto con `question` y `chat_history`.
    const ragChain = RunnableSequence.from([
      RunnablePassthrough.assign({
        // Pasamos solo la pregunta al retriever, no el historial completo.
        context: (input) => {
          if (input.question) {
            return vectorStoreRetriever.pipe(formatDocumentsAsString).invoke(input.question);
          }
          return "";
        },
      }),
      newsPrompt,
      model,
      parser
    ]);
    
    console.log("News chain ready.");
    return ragChain;
  } catch (error) {
    console.error("\n!!! FAILED TO CREATE NEWS CHAIN !!!\n", error);
    // Si falla la carga de noticias, devolvemos null para manejarlo después.
    return null;
  }
}

// --- CADENA GENERAL ---
// Cadena simple para responder preguntas generales que no requieren contexto de noticias.
// También incluye un placeholder para el historial.
const generalChain = RunnableSequence.from([
  ChatPromptTemplate.fromMessages([
    ["system", "You are a helpful assistant. Answer all questions to the best of your ability."],
    new MessagesPlaceholder("chat_history"),
    ["human", "{question}"],
  ]),
  model,
  parser
]);

// --- LÓGICA DE ENRUTAMIENTO Y EJECUCIÓN ---

async function main() {
  console.log("Starting the application...");
  // Creamos las cadenas base (sin historial) al iniciar la aplicación.
  const rawNewsChain = await createNewsChain();
  if (!rawNewsChain) {
    console.log("Exiting due to an error in news chain setup.");
    return;
  }

  // --- GESTIÓN DE HISTORIAL ---
  // Usamos un objeto en memoria para guardar los historiales de chat.
  // La clave es el ID de sesión.
  const messageStore = {};

  const getMessageHistory = (sessionId) => {
    if (messageStore[sessionId] === undefined) {
      messageStore[sessionId] = new ChatMessageHistory();
    }
    return messageStore[sessionId];
  };

  // --- CADENAS CON HISTORIAL ---
  // Envolvemos nuestras cadenas con `RunnableWithMessageHistory` para darles memoria.
  const newsChainWithHistory = new RunnableWithMessageHistory({
    runnable: rawNewsChain,
    getMessageHistory,
    inputMessagesKey: "question",
    historyMessagesKey: "chat_history",
  });

  const generalChainWithHistory = new RunnableWithMessageHistory({
    runnable: generalChain,
    getMessageHistory,
    inputMessagesKey: "question",
    historyMessagesKey: "chat_history",
  });
  
  // Interfaz de línea de comandos para interactuar con el usuario.
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout
  });
  
  // Generamos un ID de sesión único para esta ejecución del programa.
  const sessionId = uuidv4();
  console.log(`\nSession started. ID: ${sessionId}`);

  const askQuestion = () => {
    rl.question('Ask a question (or type "exit" to quit): ', async (question) => {
      if (question.toLowerCase() === "exit") {
        rl.close();
        return;
      }
      
      try {
        const classificationResult = await classificationChain.invoke({ question });
        const classification = classificationResult.trim().toLowerCase();
        console.log(`---\nClassification: ${classification}\n---`);
        
        const chainToUse = classification === 'news' ? newsChainWithHistory : generalChainWithHistory;
        
        // Usamos .stream() para obtener la respuesta en tiempo real, cumpliendo un requisito clave.
        // Pasamos la pregunta y el objeto de configuración con el `sessionId`.
        const stream = await chainToUse.stream(
          { question },
          { configurable: { sessionId } });
        
        process.stdout.write("Response: ");
        for await (const chunk of stream) {
          process.stdout.write(chunk);
        }
        console.log("\n");
        
      } catch (error) {
        console.error("\nAn error occurred:", error);
      }
      
      askQuestion();
    });
  };
  
  console.log("\nWelcome to the News Q&A System!");
  console.log("---------------------------------");
  askQuestion();
}

main().catch(err => {
  console.error("\n--- UNHANDLED ERROR IN MAIN ---\n");
  console.error(err);
  process.exit(1);
});
