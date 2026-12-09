// Turns the block list produced by generate_report.py into a .docx (needs: npm i -g docx).
const fs = require("fs");
const d = require("docx");

const [, , specPath, outPath] = process.argv;
const blocks = JSON.parse(fs.readFileSync(specPath, "utf8"));
const WIDTH = 9360; // usable twips on A4 with 2 cm margins (approx.)
const GREEN = "1F6F4A";

const run = (text, extra = {}) => new d.TextRun({ text, ...extra });
const para = (children, extra = {}) => new d.Paragraph({ children, spacing: { after: 140, line: 276 }, ...extra });
const border = { style: d.BorderStyle.SINGLE, size: 4, color: "B7C7BC" };
const borders = { top: border, bottom: border, left: border, right: border };

function pngSize(buffer) {
  return { width: buffer.readUInt32BE(16), height: buffer.readUInt32BE(20) };
}

function table({ rows, widths }) {
  const columnWidths = widths.map((w) => Math.round((w / 100) * WIDTH));
  return new d.Table({
    width: { size: WIDTH, type: d.WidthType.DXA },
    columnWidths,
    rows: rows.map((row, r) => new d.TableRow({
      tableHeader: r === 0,
      cantSplit: true,
      children: row.map((cell, i) => new d.TableCell({
        borders,
        width: { size: columnWidths[i], type: d.WidthType.DXA },
        shading: r === 0 ? { fill: "DCEBE1", type: d.ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 60, bottom: 60, left: 100, right: 100 },
        children: [new d.Paragraph({ children: [run(cell, { bold: r === 0, size: 19 })] })],
      })),
    })),
  });
}

const children = [];
for (const b of blocks) {
  if (b.type === "title") {
    children.push(para([run(b.text, { bold: true, size: 40, color: GREEN })]));
    children.push(para([run(b.sub, { size: 24 })], { spacing: { after: 40 } }));
    for (const line of b.by) {
      children.push(para([run(line, { size: 22, color: "555555" })], { spacing: { after: 40 } }));
    }
  } else if (b.type === "h") {
    children.push(new d.Paragraph({
      heading: b.level === 1 ? d.HeadingLevel.HEADING_1 : d.HeadingLevel.HEADING_2,
      children: [run(b.text)],
    }));
  } else if (b.type === "p") {
    children.push(para([run(b.text)]));
  } else if (b.type === "bullets") {
    for (const item of b.items) {
      children.push(para([run(item)], { numbering: { reference: "bullets", level: 0 }, spacing: { after: 70 } }));
    }
  } else if (b.type === "table") {
    children.push(table(b), para([]));
  } else if (b.type === "image") {
    const data = fs.readFileSync(b.path);
    const { width, height } = pngSize(data);
    const w = b.width || 620;
    children.push(para([new d.ImageRun({ type: "png", data, transformation: { width: w, height: Math.round((w * height) / width) } })],
      { alignment: d.AlignmentType.CENTER, keepNext: true, spacing: { after: 60 } }));
    children.push(para([run(b.caption, { italics: true, size: 18, color: "555555" })], { alignment: d.AlignmentType.CENTER }));
  } else if (b.type === "link") {
    const value = b.url
      ? new d.ExternalHyperlink({ link: b.url, children: [run(b.url, { style: "Hyperlink" })] })
      : run(b.text, { bold: true, highlight: "yellow" });
    children.push(para([run(`${b.label}: `, { bold: true }), value], { spacing: { after: 60 } }));
  }
}

const authors = (blocks.find((b) => b.type === "title") || {}).by || [];
const names = authors.map((line) => line.split("  ·  ")[0]).join(", ");

const doc = new d.Document({
  creator: names,
  lastModifiedBy: names,
  title: "kNN vs XGBoost for mango leaf disease classification",
  styles: {
    default: { document: { run: { font: "Calibri", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 30, bold: true, color: GREEN }, paragraph: { spacing: { before: 260, after: 140 }, outlineLevel: 0, keepNext: true } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 25, bold: true, color: GREEN }, paragraph: { spacing: { before: 180, after: 100 }, outlineLevel: 1, keepNext: true } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: d.LevelFormat.BULLET, text: "•",
    alignment: d.AlignmentType.LEFT, style: { paragraph: { indent: { left: 640, hanging: 320 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1273, right: 1273 } } },
    footers: { default: new d.Footer({ children: [new d.Paragraph({ alignment: d.AlignmentType.CENTER,
      children: [new d.TextRun({ children: [d.PageNumber.CURRENT], size: 18 })] })] }) },
    children,
  }],
});

d.Packer.toBuffer(doc).then((buffer) => fs.writeFileSync(outPath, buffer));
