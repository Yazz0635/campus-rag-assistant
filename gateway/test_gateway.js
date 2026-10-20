/**
 * test_gateway.js
 * ---------------
 * Exercises the gateway end-to-end: creates a session, asks a question,
 * then asks a follow-up in the same session to confirm the gateway is
 * correctly managing conversation history on the frontend's behalf.
 *
 * Make sure both services are running first:
 *   Terminal 1 (backend/):  uvicorn main:app --reload
 *   Terminal 2 (gateway/):  npm start
 *
 * Then in a third terminal (gateway/):
 *   node test_gateway.js
 */

const GATEWAY_URL = "http://127.0.0.1:4000";

async function main() {
  // --- Health check ---
  const health = await fetch(`${GATEWAY_URL}/api/health`).then((r) => r.json());
  console.log("✅ Health check:", health, "\n");

  // --- Start a session ---
  const { sessionId } = await fetch(`${GATEWAY_URL}/api/session`, {
    method: "POST",
  }).then((r) => r.json());
  console.log(`🆕 Session started: ${sessionId}\n`);

  // --- First question ---
  const q1 = "What is the minimum attendance requirement to write the FAT?";
  const result1 = await askViaGateway(sessionId, q1);
  printResult(q1, result1);

  // --- Follow-up (relies on gateway remembering history) ---
  const q2 = "What happens if a student doesn't meet that requirement?";
  const result2 = await askViaGateway(sessionId, q2);
  printResult(q2, result2);
}

async function askViaGateway(sessionId, question) {
  const response = await fetch(`${GATEWAY_URL}/api/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sessionId, question }),
  });

  if (!response.ok) {
    const errorBody = await response.text();
    throw new Error(`Gateway error ${response.status}: ${errorBody}`);
  }

  return response.json();
}

function printResult(question, result) {
  console.log("=".repeat(60));
  console.log(`❓ ${question}`);
  console.log("-".repeat(60));
  console.log(result.answer);
  console.log("\n📚 Sources:");
  for (const s of result.sources || []) {
    const page = s.page !== null && s.page !== undefined ? ` (page ${s.page})` : "";
    console.log(`  - ${s.source}${page}`);
  }
  console.log();
}

main().catch((err) => {
  console.error("❌ Test failed:", err.message);
  process.exit(1);
});
