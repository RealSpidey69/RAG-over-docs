import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

const storage = localStorage;
const workspace = storage.getItem("folio-workspace") || crypto.randomUUID();
storage.setItem("folio-workspace", workspace);

async function request(path, body) {
  const headers = { "X-Workspace": workspace };
  if (!(body instanceof FormData)) headers["Content-Type"] = "application/json";
  const response = await fetch(path, { method: "POST", body, headers });
  const data = await response.json();
  if (!response.ok) throw Error(typeof data.detail === "string" ? data.detail : "Check the request and try again");
  return data;
}

function App() {
  const [documents, setDocuments] = useState(() => JSON.parse(storage.getItem("folio-documents") || "[]"));
  const [file, setFile] = useState(null);
  const [strategy, setStrategy] = useState("paragraph");
  const [selected, setSelected] = useState("");
  const [question, setQuestion] = useState("");
  const [asked, setAsked] = useState("");
  const [result, setResult] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [asking, setAsking] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [askError, setAskError] = useState("");

  async function upload(event) {
    event.preventDefault();
    if (!file) return;
    const form = event.currentTarget;
    const data = new FormData();
    data.set("file", file);
    data.set("strategy", strategy);
    setUploading(true);
    setUploadError("");
    try {
      const doc = await request("/api/documents", data);
      const updated = [...documents, doc];
      storage.setItem("folio-documents", JSON.stringify(updated));
      setDocuments(updated);
      form.reset();
      setFile(null);
    } catch (error) {
      setUploadError(error.message);
    } finally {
      setUploading(false);
    }
  }

  async function ask(event) {
    event.preventDefault();
    if (!question.trim()) return;
    setAsking(true);
    setAskError("");
    setResult(null);
    setAsked(question.trim());
    try {
      setResult(await request("/api/ask", JSON.stringify({
        question: question.trim(), document_id: selected || null,
      })));
    } catch (error) {
      setAskError(error.message);
    } finally {
      setAsking(false);
    }
  }

  return <>
    <header><span className="brand"><i aria-hidden="true">≡</i> Folio</span><span>PDF workspace</span></header>
    <main>
      <aside>
        <h2>Documents</h2>
        <form className="upload" onSubmit={upload}>
          <label>PDF file<input type="file" accept="application/pdf,.pdf" required onChange={event=>setFile(event.target.files[0] || null)}/></label>
          <label>Chunking strategy<select value={strategy} onChange={event=>setStrategy(event.target.value)}>
            <option value="paragraph">Paragraph</option>
            <option value="overlap">Overlapping windows</option>
            <option value="fixed">Fixed windows</option>
          </select></label>
          <button disabled={uploading || !file}>{uploading ? "Indexing…" : "Upload PDF"}</button>
        </form>
        {uploadError && <p role="alert">{uploadError}</p>}
        <ul>{documents.map(doc=><li key={doc.id}><strong>{doc.filename}</strong><small>{doc.pages} pages · {doc.chunks} chunks · {doc.strategy}</small></li>)}</ul>
        {!documents.length && <p>No PDFs indexed yet.</p>}
      </aside>
      <section className="workspace">
        <h1>Ask your documents</h1>
        <form className="question" onSubmit={ask}>
          <label>Search in<select value={selected} onChange={event=>setSelected(event.target.value)}>
            <option value="">All uploaded documents</option>
            {documents.map(doc=><option key={doc.id} value={doc.id}>{doc.filename}</option>)}
          </select></label>
          <label>Question<textarea value={question} onChange={event=>setQuestion(event.target.value)}
            placeholder="What would you like to know?" rows="3" maxLength="1000" required/></label>
          <button disabled={!documents.length || asking || question.trim().length < 2}>{asking ? "Searching…" : "Find answer"}</button>
        </form>
        {askError && <p role="alert">{askError}</p>}
        {result && <article className="result" aria-live="polite">
          <h2>{asked}</h2>
          {result.abstained ? <p>{result.answer}</p> :
            <p className="answer">{result.claims.map((claim,index)=><React.Fragment key={index}>
              {claim.text} <a className="cite" href={"#source-"+claim.citation} aria-label={"Source "+claim.citation}>{claim.citation}</a>{" "}
            </React.Fragment>)}</p>}
          {result.citations.length > 0 && <div className="sources"><h3>Sources</h3>
            {result.citations.map(source=><details id={"source-"+source.id} key={source.id} open>
              <summary>{source.id}. {source.filename} · page {source.page}</summary><blockquote>{source.text}</blockquote>
            </details>)}</div>}
        </article>}
      </section>
    </main>
  </>;
}
createRoot(document.getElementById("root")).render(<App/>);
