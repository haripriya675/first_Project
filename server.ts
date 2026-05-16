import express from 'express';
import path from 'path';
import multer from 'multer';
import { PDFParse } from 'pdf-parse';
import cors from 'cors';
import { createServer as createViteServer } from 'vite';
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { PromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { RunnableSequence, RunnablePassthrough } from "@langchain/core/runnables";
import * as dotenv from 'dotenv';

dotenv.config();

const app = express();
const PORT = 3000;

app.use(cors());
app.use(express.json({ limit: '50mb' }));

const upload = multer({ storage: multer.memoryStorage() });

// Simplified In-Memory Vector Store for RAG
interface SimpleDoc {
  text: string;
  embedding: number[];
}
let simpleDocs: SimpleDoc[] = [];

function cosineSimilarity(vecA: number[], vecB: number[]) {
  const dotProduct = vecA.reduce((sum, a, i) => sum + a * vecB[i], 0);
  const magA = Math.sqrt(vecA.reduce((sum, a) => sum + a * a, 0));
  const magB = Math.sqrt(vecB.reduce((sum, b) => sum + b * b, 0));
  return dotProduct / (magA * magB);
}

app.post('/api/upload', upload.single('file'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No file uploaded' });
    }

    const parser = new PDFParse({ data: req.file.buffer });
    const result = await parser.getText();
    const text = result.text;
    await parser.destroy();

    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: 1000,
      chunkOverlap: 200,
    });

    const chunks = await splitter.splitText(text);

    const embeddings = new GoogleGenerativeAIEmbeddings({
      apiKey: process.env.GEMINI_API_KEY,
      model: "text-embedding-004", // Updated model name
    });

    const vectors = await embeddings.embedDocuments(chunks);
    
    simpleDocs = chunks.map((t, i) => ({
      text: t,
      embedding: vectors[i],
    }));

    res.json({ message: 'File processed and indexed successfully', chunks: chunks.length });
  } catch (error: any) {
    console.error('Error processing PDF:', error);
    res.status(500).json({ error: error.message });
  }
});

app.post('/api/chat', async (req, res) => {
  try {
    const { message, systemPrompt } = req.body;

    if (!process.env.GEMINI_API_KEY) {
      return res.status(500).json({ error: 'GEMINI_API_KEY is not configured' });
    }

    const model = new ChatGoogleGenerativeAI({
      model: "gemini-3-flash-preview",
      apiKey: process.env.GEMINI_API_KEY,
      maxOutputTokens: 2048,
    });

    let context = "";
    if (simpleDocs.length > 0) {
      const embeddings = new GoogleGenerativeAIEmbeddings({
        apiKey: process.env.GEMINI_API_KEY,
        model: "text-embedding-004",
      });
      const queryVector = await embeddings.embedQuery(message);
      
      const similarityResults = simpleDocs
        .map(doc => ({
          text: doc.text,
          score: cosineSimilarity(queryVector, doc.embedding)
        }))
        .sort((a, b) => b.score - a.score)
        .slice(0, 3);
        
      context = similarityResults.map(r => r.text).join("\n\n");
    }

    const template = `
    ${systemPrompt || "You are a helpful AI assistant."}
    
    Context from uploaded documents:
    {context}
    
    User Query: {question}
    
    Helpful Answer:`;

    const prompt = PromptTemplate.fromTemplate(template);

    const chain = RunnableSequence.from([
      {
        context: () => context,
        question: new RunnablePassthrough(),
      },
      prompt,
      model,
      new StringOutputParser(),
    ]);

    const response = await chain.invoke(message);
    res.json({ text: response });

  } catch (error: any) {
    console.error('Chat error:', error);
    res.status(500).json({ error: error.message });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
