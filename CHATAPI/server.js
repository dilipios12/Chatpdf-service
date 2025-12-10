const express = require("express");
const cors = require("cors");
const bodyParser = require("body-parser");
const multer = require("multer");
const fs = require("fs");
const pdfParse = require("pdf-parse");
const crypto = require("crypto");
const path = require("path");
const PDFDocument = require("pdfkit");
const mongoose = require("mongoose");
const pRetry = require("p-retry").default;

const fetch = (...args) =>
  import("node-fetch").then(({ default: fetch }) => fetch(...args));

/* ---------------- Config ---------------- */
const TOGETHER_API_KEY =
  process.env.TOGETHER_API_KEY ||
  "9b95f35ce1e2044a91852f23f0f6e554bfb128ced09848fe0447e7f0fc57a6d6";
const MONGODB_URI = process.env.MONGODB_URI || "mongodb://127.0.0.1:27017/pdfqa";
const PORT = process.env.PORT || 4000;
const UPLOAD_DIR = path.join(__dirname, "uploads");
const GENERATED_DIR = path.join(__dirname, "generated");
const UPLOAD_LIMIT_BYTES = 50 * 1024 * 1024; // 50MB

if (!TOGETHER_API_KEY) {
  console.warn("Warning: TOGETHER_API_KEY not set. Set env var TOGETHER_API_KEY.");
}

/* ---------------- Folders ---------------- */
if (!fs.existsSync(UPLOAD_DIR)) fs.mkdirSync(UPLOAD_DIR, { recursive: true });
if (!fs.existsSync(GENERATED_DIR))
  fs.mkdirSync(GENERATED_DIR, { recursive: true });

/* ---------------- Mongoose ---------------- */
mongoose.set("strictQuery", false);
mongoose
  .connect(MONGODB_URI)
  .then(() => console.log("MongoDB connected"))
  .catch((err) => {
    console.error("MongoDB connection error:", err);
    process.exit(1);
  });

const FileSchema = new mongoose.Schema({
  fileId: { type: String, index: true },
  originalName: String,
  filename: String,
  path: String,
  size: Number,
  uploadedAt: { type: Date, default: Date.now },
  chunksCount: Number,
});
const ChunkSchema = new mongoose.Schema({
  fileId: String,
  index: Number,
  text: String,
  embedding: { type: [Number], default: [] },
});

const FileModel = mongoose.model("File", FileSchema);
const ChunkModel = mongoose.model("Chunk", ChunkSchema);

/* ---------------- App ---------------- */
const app = express();
app.use(cors());
app.use(bodyParser.json({ limit: "100mb" }));
app.use(bodyParser.urlencoded({ extended: true, limit: "100mb" }));

// Serve static files
app.use("/generated", express.static(GENERATED_DIR));
app.use("/uploads", express.static(UPLOAD_DIR));

/* ---------------- Multer ---------------- */
const upload = multer({
  dest: UPLOAD_DIR,
  limits: { fileSize: UPLOAD_LIMIT_BYTES },
});

/* ---------------- Helpers ---------------- */

// Chunk text intelligently
function chunkText(text, maxLen = 1200, overlap = 250) {
  const chunks = [];
  let start = 0;
  const len = text.length;
  while (start < len) {
    let end = Math.min(start + maxLen, len);
    if (end < len) {
      const slice = text.slice(start, end);
      const lastBreak = Math.max(
        slice.lastIndexOf(". "),
        slice.lastIndexOf("? "),
        slice.lastIndexOf("! "),
        slice.lastIndexOf("\n"),
        slice.lastIndexOf(" ")
      );
      if (lastBreak > 0 && lastBreak > maxLen / 4) end = start + lastBreak + 1;
    }
    const chunk = text.slice(start, end).trim();
    if (chunk) chunks.push(chunk);
    start = Math.max(end - overlap, end);
    if (start <= end && end === len) break;
  }
  return chunks;
}

// Cosine similarity
function cosineSim(a = [], b = []) {
  if (!a || !b || a.length === 0 || b.length === 0 || a.length !== b.length) return 0;
  let dot = 0,
    na = 0,
    nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na === 0 || nb === 0) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

// Safe JSON parse
async function safeParseJson(res) {
  const ct = res.headers.get("content-type") || "";
  const text = await res.text();
  if (ct.includes("application/json")) {
    try {
      return JSON.parse(text);
    } catch (e) {
      return { error: "Invalid JSON returned", raw: text };
    }
  } else {
    return { error: "Non-JSON response", raw: text };
  }
}

// Get embedding with retry
async function getEmbedding(text) {
  if (!TOGETHER_API_KEY) throw new Error("TOGETHER_API_KEY not set");
  return pRetry(
    async () => {
      const res = await fetch("https://api.together.xyz/v1/embeddings", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${TOGETHER_API_KEY}`,
        },
        body: JSON.stringify({
          model: "togethercomputer/m2-bert-80M-32k-retrieval",
          input: text,
        }),
      });
      if (!res.ok) {
        const t = await res.text();
        throw new Error(`Embedding API error ${res.status}: ${t}`);
      }
      const data = await res.json();
      if (!data?.data?.[0]?.embedding) throw new Error("Invalid embedding response");
      return data.data[0].embedding;
    },
    { retries: 3, minTimeout: 500 }
  );
}

// Chat with Together API with retry
async function chatWithTogether(messages, maxTokens = 600, temperature = 0.1) {
  if (!TOGETHER_API_KEY) throw new Error("TOGETHER_API_KEY not set");
  return pRetry(
    async () => {
      const res = await fetch("https://api.together.xyz/v1/chat/completions", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${TOGETHER_API_KEY}`,
        },
        body: JSON.stringify({
          model: "deepseek-ai/DeepSeek-V3",
          messages,
          max_tokens: maxTokens,
          temperature,
        }),
      });
      if (!res.ok) {
        const t = await res.text();
        throw new Error(`Chat API error ${res.status}: ${t}`);
      }
      const data = await res.json();
      return data.choices?.[0]?.message?.content?.trim() || "";
    },
    {
      retries: 2,
      minTimeout: 500,
      onFailedAttempt: (err) =>
        console.warn(`Chat attempt ${err.attemptNumber} failed: ${err.message}`),
    }
  );
}

/* ---------------- Routes ---------------- */

// Health
app.get("/status", (req, res) => res.json({ ok: true }));

// Upload single PDF
app.post("/upload", upload.single("file"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No file uploaded" });
    const pdfBuffer = fs.readFileSync(req.file.path);
    const pdfData = await pdfParse(pdfBuffer);
    const rawText = (pdfData.text || "").replace(/\s+/g, " ").trim();
    const fileId = crypto.randomUUID();

    const fileDoc = await FileModel.create({
      fileId,
      originalName: req.file.originalname,
      filename: req.file.filename,
      path: `/uploads/${req.file.filename}`,
      size: req.file.size,
      chunksCount: 0,
    });

    if (!rawText || rawText.length < 20) {
      return res.json({
        ok: true,
        pdfLink: fileDoc.path,
        fileId,
        indexed_chunks: 0,
        warning: "No text found in PDF",
      });
    }

    const chunks = chunkText(rawText, 1200, 250);
    for (let i = 0; i < chunks.length; i++) {
      try {
        const emb = await getEmbedding(chunks[i]);
        await ChunkModel.create({ fileId, index: i, text: chunks[i], embedding: emb });
      } catch (err) {
        console.error(`Embedding failed for chunk ${i}:`, err.message || err);
      }
    }

    await FileModel.updateOne({ fileId }, { $set: { chunksCount: chunks.length } });

    return res.json({ ok: true, pdfLink: fileDoc.path, fileId, indexed_chunks: chunks.length });
  } catch (err) {
    console.error("UPLOAD ERROR:", err);
    res.status(500).json({ error: String(err) });
  }
});

// Normal chat (no PDF)
app.post("/chat-normal", async (req, res) => {
  try {
    const { question } = req.body;
    if (!question) return res.status(400).json({ error: "question required" });
    const answer = await chatWithTogether([{ role: "user", content: question }], 600, 0.3);
    res.json({ answer });
  } catch (err) {
    console.error("CHAT-NORMAL ERROR:", err);
    res.status(500).json({ error: String(err) });
  }
});

// PDF chat
app.post("/chat", async (req, res) => {
  try {
    const { question, fileId } = req.body;
    if (!question) return res.status(400).json({ error: "question required" });

    const chunks = fileId ? await ChunkModel.find({ fileId }).lean() : await ChunkModel.find({}).lean();
    if (!chunks || chunks.length === 0) {
      const fallback = await chatWithTogether([{ role: "user", content: question }], 400, 0.3);
      return res.json({ answer: `No indexed PDF data found. Fallback answer:\n\n${fallback}`, sources: [] });
    }

    const qVec = await getEmbedding(question);
    const scored = chunks
      .map((c) => ({ c, score: cosineSim(qVec, c.embedding || []) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, 12);
    const top = scored.length ? scored.slice(0, 6) : [];
    const context = top.map((t, i) => `Source ${i + 1} (score: ${t.score.toFixed(3)}):\n${t.c.text}`).join("\n\n---\n\n");

    const systemPrompt = `You are an assistant. Answer the user's question ONLY using the context below from the PDF(s). If the answer is not present, reply: "I couldn't find the answer in the provided document." Context:\n\n${context}`;

    const answer = await chatWithTogether(
      [
        { role: "system", content: systemPrompt },
        { role: "user", content: question },
      ],
      700,
      0.1
    );

    let mcq = "";
    try {
      const mcqPrompt = `Using ONLY the context above, create 3 short MCQs (4 options A-D each), mark the correct answer and provide one-line explanation for each.`;
      mcq = await chatWithTogether([{ role: "system", content: mcqPrompt }], 800, 0.2);
    } catch (err) {
      console.warn("MCQ generation failed:", err.message || err);
    }

    res.json({ answer, mcq, sources: top.map((t) => ({ score: t.score, snippet: t.c.text.slice(0, 400) })) });
  } catch (err) {
    console.error("CHAT ERROR:", err);
    res.status(500).json({ error: String(err) });
  }
});

const fontPath = path.join(__dirname, "fonts", "NotoSansDevanagari-Regular.ttf");
if (fs.existsSync(fontPath)) {
  doc.font(fontPath);
} else {
  console.warn("Font not found, using default");
}

// Generate answer PDF

// ------------------ Generate PDF ------------------
app.post("/generate-pdf", async (req, res) => {
  try {
    const { answer, title = "Answer" } = req.body;
    if (!answer) return res.status(400).json({ error: "answer required" });

    const fileName = `answer_${Date.now()}.pdf`;
    const filePath = path.join(GENERATED_DIR, fileName);
    const doc = new PDFDocument({ margin: 40 });
    const stream = fs.createWriteStream(filePath);
    doc.pipe(stream);

    // Hindi font
    const fontPath = path.join(__dirname, "fonts", "NotoSansDevanagari-Regular.ttf");
    if (fs.existsSync(fontPath)) {
      doc.font(fontPath);
    } else {
      console.warn("Font not found, using default. Download NotoSansDevanagari-Regular.ttf in /fonts");
    }
    doc.fontSize(16).text(title, { underline: true });
    doc.moveDown();
    doc.fontSize(12).text(answer, { lineGap: 4 });
    doc.end();
    stream.on("finish", () => {
      const fullURL = `${req.protocol}://${req.get("host")}/generated/${fileName}`;
      res.json({ downloadURL: fullURL });
    });
  } catch (err) { res.status(500).json({ error: String(err) }); }
});

// Start server
app.listen(PORT, () => console.log(`Server running on port ${PORT}`));
