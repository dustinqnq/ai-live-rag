import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

function getArg(flag) {
  const index = process.argv.indexOf(flag);
  if (index === -1 || index + 1 >= process.argv.length) return null;
  return process.argv[index + 1];
}

const inputPath = getArg("--input");
const outputPath = getArg("--output");
const previewPath = getArg("--preview");

if (!inputPath || !outputPath) {
  console.error("Usage: node build_langfuse_messages_excel.mjs --input <input.json> --output <output.xlsx> [--preview <preview.png>]");
  process.exit(1);
}

const raw = await fs.readFile(inputPath, "utf8");
const records = JSON.parse(raw);

const rows = records.map((record) => {
  const messages = record?.输入?.关键字参数?.消息 ?? [];
  const intent = record?.输出?.意图 ?? "";
  return [
    record?.编号 ?? "",
    record?.时间 ?? "",
    JSON.stringify(
      messages.map((msg) => ({
        user: msg?.角色 ?? "",
        content: msg?.内容 ?? "",
      })),
      null,
      2,
    ),
    intent,
  ];
});

const workbook = Workbook.create();
const sheet = workbook.worksheets.add("Langfuse消息");
sheet.showGridLines = false;
sheet.freezePanes.freezeRows(1);

const headers = [["编号", "时间", "消息内容", "输出意图"]];
sheet.getRange("A1:D1").values = headers;

if (rows.length > 0) {
  sheet.getRangeByIndexes(1, 0, rows.length, 4).values = rows;
}

const headerRange = sheet.getRange("A1:D1");
headerRange.format.fill = { color: "#DCE6F1" };
headerRange.format.font = { bold: true, color: "#1F1F1F", name: "Aptos" };
headerRange.format.horizontalAlignment = "Center";
headerRange.format.verticalAlignment = "Center";
headerRange.format.rowHeight = 26;
headerRange.format.borders = { preset: "all", style: "thin", color: "#B8C4D6" };

const bodyRange = rows.length > 0 ? sheet.getRangeByIndexes(1, 0, rows.length, 4) : null;
if (bodyRange) {
  bodyRange.format.verticalAlignment = "Top";
  bodyRange.format.borders = { preset: "all", style: "thin", color: "#E1E7EF" };
  bodyRange.getColumn(0).format.horizontalAlignment = "Left";
  bodyRange.getColumn(1).format.horizontalAlignment = "Left";
  bodyRange.getColumn(2).format.horizontalAlignment = "Left";
  bodyRange.getColumn(3).format.horizontalAlignment = "Center";
  bodyRange.getColumn(2).format.wrapText = true;
}

sheet.getRange("A:D").format.font = { name: "Aptos", size: 11, color: "#1F1F1F" };
sheet.getRange("A:A").format.columnWidth = 34;
sheet.getRange("B:B").format.columnWidth = 24;
sheet.getRange("C:C").format.columnWidth = 80;
sheet.getRange("D:D").format.columnWidth = 14;

if (rows.length > 0) {
  for (let rowIndex = 2; rowIndex <= rows.length + 1; rowIndex += 1) {
    sheet.getRange(`C${rowIndex}`).format.rowHeight = 78;
  }
}

const inspect = await workbook.inspect({
  kind: "table",
  range: `Langfuse消息!A1:D${Math.min(rows.length + 1, 10)}`,
  include: "values",
  tableMaxRows: Math.min(rows.length + 1, 10),
  tableMaxCols: 4,
});
console.log(inspect.ndjson);

const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  summary: "final formula error scan",
});
console.log(errors.ndjson);

if (previewPath) {
  const preview = await workbook.render({
    sheetName: "Langfuse消息",
    range: `A1:D${Math.min(rows.length + 1, 20)}`,
    scale: 2,
    format: "png",
    autoCrop: "all",
  });
  await fs.mkdir(path.dirname(previewPath), { recursive: true });
  await fs.writeFile(previewPath, new Uint8Array(await preview.arrayBuffer()));
}

await fs.mkdir(path.dirname(outputPath), { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);

console.log(`Saved workbook to ${outputPath}`);
