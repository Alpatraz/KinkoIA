// app/api/faq-ai/route.ts
import { NextRequest, NextResponse } from "next/server";
import fs from "node:fs/promises";
import path from "node:path";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const revalidate = 0;

/* =========================
   Types
========================= */

type FaqAiRequest = { q: string; lang?: string };

type IndexChunk = {
  id: string;
  url: string;
  title?: string;
  text: string;
  tokens?: number;
};

type IndexFile = { chunks: IndexChunk[] };

type Retrieved = { chunk: IndexChunk; score: number };

type EventItem = {
  title: string;
  start: string; // ISO
  end?: string;
  location?: string;
  url?: string;
  organizer?: string;
  tags?: string[];
};

type ShopifyVariant = {
  id: string;
  title: string;
  sku?: string;
  price?: string;
  compareAtPrice?: string | null;
  availableForSale?: boolean;
  inventoryQuantity?: number | null;
};

type ShopifyProduct = {
  id: string;
  title: string;
  handle: string;
  url: string;
  description?: string;
  productType?: string;
  tags?: string[];
  variants: ShopifyVariant[];
};

type ShopifyMetaobjectField = {
  key: string;
  value: string | null;
};

type ShopifyMetaobjectNode = {
  id: string;
  type: string;
  handle: string;
  fields: ShopifyMetaobjectField[];
};

/* =========================
   CORS utils
========================= */

function corsHeaders(req: NextRequest): Headers {
  const origin = req.headers.get("origin") ?? "*";
  const h = new Headers();
  h.set("Access-Control-Allow-Origin", origin);
  h.set("Vary", "Origin");
  h.set("Access-Control-Allow-Methods", "OPTIONS, POST");
  h.set("Access-Control-Allow-Headers", "Content-Type, Authorization");
  h.set("Access-Control-Max-Age", "86400");
  h.set("Content-Type", "application/json; charset=utf-8");
  return h;
}

export async function OPTIONS(req: NextRequest) {
  return new NextResponse(null, { status: 204, headers: corsHeaders(req) });
}

/* =========================
   Lecture de l'index / fallback
========================= */

let cachedIndex: IndexFile | null = null;

async function loadIndex(): Promise<IndexFile> {
  if (cachedIndex) return cachedIndex;

  const root = process.cwd();
  const indexPath = path.join(root, "ingested", "index.json");
  const ingestedDir = path.join(root, "ingested");

  try {
    const buf = await fs.readFile(indexPath, "utf8");
    const parsed = JSON.parse(buf) as any;

    if (parsed && Array.isArray(parsed.entries)) {
      const chunks: IndexChunk[] = parsed.entries.map((e: any, i: number) => ({
        id: String(e.id ?? i),
        url: String(e.source ? "https://" + String(e.source).replaceAll("_", "/") : ""),
        title: e.source ? String(e.source) : undefined,
        text: String(e.text ?? ""),
      }));
      cachedIndex = { chunks };
      return cachedIndex;
    }

    if (parsed && Array.isArray(parsed.chunks)) {
      const chunks = (parsed as { chunks: unknown[] }).chunks.map((c, i) => {
        const obj = c as Record<string, unknown>;
        return {
          id: String(obj.id ?? i.toString()),
          url: String(obj.url ?? ""),
          title: obj.title ? String(obj.title) : undefined,
          text: String(obj.text ?? (obj as any).content ?? ""),
          tokens: typeof obj.tokens === "number" ? obj.tokens : undefined,
        } satisfies IndexChunk;
      });
      cachedIndex = { chunks };
      return cachedIndex;
    }
  } catch {
    // ignore
  }

  const chunks: IndexChunk[] = [];
  try {
    const files = await fs.readdir(ingestedDir);
    for (const file of files) {
      if (!file.toLowerCase().endsWith(".md")) continue;
      const full = path.join(ingestedDir, file);
      const content = await fs.readFile(full, "utf8");
      const guessedUrl = file
        .replaceAll("_", "/")
        .replace(/\.md$/i, "")
        .replace(/^https?:\/\//i, "");
      chunks.push({
        id: file,
        url: "https://" + guessedUrl,
        title: file,
        text: content,
      });
    }
  } catch {
    // index vide si rien
  }

  cachedIndex = { chunks };
  return cachedIndex;
}

/* =========================
   Récupération : scoring TF-IDF-ish
========================= */

function tokenize(s: string): string[] {
  return s
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .split(/\s+/)
    .filter(Boolean);
}

function buildIdfMap(chunks: IndexChunk[]): Map<string, number> {
  const df = new Map<string, number>();
  const N = Math.max(1, chunks.length);
  for (const ch of chunks) {
    const seen = new Set<string>();
    for (const t of new Set(tokenize(ch.text))) {
      if (seen.has(t)) continue;
      seen.add(t);
      df.set(t, (df.get(t) ?? 0) + 1);
    }
  }
  const idf = new Map<string, number>();
  df.forEach((v, k) => {
    idf.set(k, Math.log((1 + N) / (1 + v)) + 1);
  });
  return idf;
}

function scoreChunk(queryTokens: string[], ch: IndexChunk, idf: Map<string, number>): number {
  if (!ch.text) return 0;
  const tokens = tokenize(ch.text);
  if (tokens.length === 0) return 0;

  const tf = new Map<string, number>();
  for (const t of tokens) tf.set(t, (tf.get(t) ?? 0) + 1);

  let score = 0;
  for (const qt of queryTokens) {
    const f = tf.get(qt) ?? 0;
    const w = idf.get(qt) ?? 0;
    score += f * w;
  }

  if (ch.title) {
    const titleTokens = new Set(tokenize(ch.title));
    let hits = 0;
    for (const qt of queryTokens) if (titleTokens.has(qt)) hits++;
    score *= 1 + Math.min(0.3, hits * 0.05);
  }

  return score;
}

function topK(context: IndexFile, q: string, k = 6): Retrieved[] {
  const chunks = context.chunks ?? [];
  if (chunks.length === 0) return [];
  const qTokens = tokenize(q).slice(0, 24);
  const idf = buildIdfMap(chunks);

  return chunks
    .map((ch) => ({ chunk: ch, score: scoreChunk(qTokens, ch, idf) }))
    .filter((r) => r.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, k);
}

/* =========================
   Événements (fichier + ENV + live Shopify)
========================= */

function toISO(raw?: string): string | null {
  if (!raw || typeof raw !== "string") return null;
  const s = raw.trim();
  if (/[T ]\d{2}:\d{2}/.test(s)) {
    const d = new Date(s);
    return isNaN(d.getTime()) ? null : d.toISOString();
  }
  if (/^\d{4}-\d{2}-\d{2}$/.test(s)) {
    const d = new Date(s + "T00:00:00Z");
    return isNaN(d.getTime()) ? null : d.toISOString();
  }
  const d = new Date(s);
  return isNaN(d.getTime()) ? null : d.toISOString();
}

function asEventItem(o: any): EventItem | null {
  if (!o || typeof o !== "object") return null;

  const title =
    (typeof o.title === "string" && o.title) ||
    (typeof o.name === "string" && o.name) ||
    "";

  const rawStart =
    (typeof o.start === "string" && o.start) ||
    (typeof o.date === "string" && o.date) ||
    (typeof o.when === "string" && o.when) ||
    (typeof o.start_at === "string" && o.start_at) ||
    (typeof o.starts_at === "string" && o.starts_at) ||
    (typeof o.startDate === "string" && o.startDate) ||
    (typeof o.start_date === "string" && o.start_date) ||
    "";

  const startISO = toISO(rawStart);
  if (!title || !startISO) return null;

  const rawEnd =
    (typeof o.end === "string" && o.end) ||
    (typeof o.end_at === "string" && o.end_at) ||
    (typeof o.ends_at === "string" && o.ends_at) ||
    (typeof o.endDate === "string" && o.endDate) ||
    (typeof o.end_date === "string" && o.end_date) ||
    "";

  const endISO = toISO(rawEnd) || undefined;

  const location =
    (typeof o.location === "string" && o.location) ||
    (typeof o.city === "string" && o.city) ||
    (typeof o.venue === "string" && o.venue) ||
    (typeof o.place === "string" && o.place) ||
    undefined;

  const url =
    (typeof o.url === "string" && o.url) ||
    (typeof o.href === "string" && o.href) ||
    (typeof o.link === "string" && o.link) ||
    undefined;

  const organizer =
    (typeof o.organizer === "string" && o.organizer) ||
    (typeof o.org === "string" && o.org) ||
    (typeof o.host === "string" && o.host) ||
    (typeof o.provider === "string" && o.provider) ||
    (typeof o.brand === "string" && o.brand) ||
    undefined;

  let tags: string[] | undefined;
  if (Array.isArray(o.tags)) {
    tags = o.tags.filter((t: any) => typeof t === "string");
  } else if (typeof o.tag === "string") {
    tags = [o.tag];
  } else if (Array.isArray(o.categories)) {
    tags = o.categories.filter((t: any) => typeof t === "string");
  } else if (typeof o.category === "string") {
    tags = [o.category];
  } else {
    tags = undefined;
  }

  return {
    title,
    start: startISO,
    end: endISO,
    location,
    url,
    organizer,
    tags,
  };
}

const EVENTS_SOURCE = (process.env.EVENTS_SOURCE || "file").toLowerCase() as
  | "file"
  | "env"
  | "merge";

async function readEventsFromFile(): Promise<{
  events: EventItem[];
  ok: boolean;
  reason?: string;
  filePath: string;
}> {
  const filePath = path.join(process.cwd(), "public", "events.json");
  try {
    const raw = await fs.readFile(filePath, "utf8");
    const arr = JSON.parse(raw);
    if (!Array.isArray(arr)) {
      return { events: [], ok: false, reason: "JSON racine non-array", filePath };
    }
    const events = arr.map(asEventItem).filter(Boolean) as EventItem[];
    return { events, ok: true, filePath };
  } catch (e: any) {
    return { events: [], ok: false, reason: e?.message || "readFile error", filePath };
  }
}

function readEventsFromEnv(): { events: EventItem[]; ok: boolean } {
  const out: EventItem[] = [];
  const plural = process.env.NEXT_EVENTS_JSON;
  if (plural) {
    try {
      const arr = JSON.parse(plural);
      if (Array.isArray(arr)) {
        for (const x of arr) {
          const e = asEventItem(x);
          if (e) out.push(e);
        }
      }
    } catch {
      // ignore
    }
  }
  const singular = process.env.NEXT_EVENT_JSON;
  if (singular) {
    try {
      const o = JSON.parse(singular);
      const e = asEventItem(o);
      if (e) out.push(e);
    } catch {
      // ignore
    }
  }
  return { events: out, ok: true };
}

/* =========================
   Filtrage & formatage Events
========================= */

function normalize(s: string): string {
  return (s || "").toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
}

function detectOrganizer(q: string): string | null {
  const m = normalize(q);
  const pairs: Array<[string, string]> = [
    ["sunfuki", "sunfuki"],
    ["studios unis", "studios unis"],
    ["studiosunis", "studios unis"],
    ["wkc", "wkc"],
    ["naska", "naska"],
    ["wako", "wako"],
    ["jga kenpo", "jga kenpo"],
    ["jgakenpo", "jga kenpo"],
    ["quebec open", "quebec open"],
    ["québec open", "quebec open"],
    ["quebecopen", "quebec open"],
  ];
  for (const [needle, canon] of pairs) {
    if (m.includes(needle)) return canon;
  }
  return null;
}

function parseYear(q: string): number | null {
  const m = q.match(/\b(20\d{2})\b/);
  if (!m) return null;
  const y = parseInt(m[1], 10);
  return y >= 2000 && y <= 2100 ? y : null;
}

function matchOrganizer(e: EventItem, org: string): boolean {
  const o = normalize(org);
  const orga = normalize(e.organizer || "");
  const title = normalize(e.title || "");
  const tags = (e.tags || []).map(normalize);
  return orga.includes(o) || title.includes(o) || tags.some((t) => t.includes(o));
}

function filterEvents(
  events: EventItem[],
  opts: { org?: string | null; year?: number | null; includePast?: boolean } = {}
): EventItem[] {
  const now = Date.now();
  return events.filter((e) => {
    const t = Date.parse(e.start);
    if (Number.isNaN(t)) return false;
    if (!opts.includePast && t < now) return false;
    if (opts.year && new Date(t).getUTCFullYear() !== opts.year) return false;
    if (opts.org && !matchOrganizer(e, opts.org)) return false;
    return true;
  });
}

function pickNextEvent(events: EventItem[], org?: string | null): EventItem | null {
  const list = filterEvents(events, { org: org ?? undefined, includePast: false });
  if (list.length === 0) return null;
  list.sort((a, b) => Date.parse(a.start) - Date.parse(b.start));
  return list[0];
}

function normalizeUrl(u: string): string {
  try {
    const x = new URL(u);
    x.hostname = x.hostname.replace(/^www\./, "");
    return x.toString();
  } catch {
    return u.replace("://www.", "://");
  }
}

function formatEventLine(e: EventItem): string {
  const d = new Date(e.start);
  const date = d.toLocaleDateString("fr-CA", {
    year: "numeric",
    month: "long",
    day: "numeric",
  });
  const parts = [
    `**${e.title}** — ${date}`,
    e.location ? `à ${e.location}` : null,
    e.organizer ? `(organisateur : ${e.organizer})` : null,
  ].filter(Boolean);
  const head = parts.join(" ");
  const link = e.url ? `\n→ [Calendrier des compétitions](${normalizeUrl(e.url)})` : "";
  return head + link;
}

/* =========================
   Résultats passés (JSON)
========================= */

async function loadResultsChunks(): Promise<IndexChunk[]> {
  const root = process.cwd();
  const dir = path.join(root, "public", "results");
  const out: IndexChunk[] = [];
  try {
    const files = await fs.readdir(dir);
    for (const f of files) {
      if (!f.toLowerCase().endsWith(".json")) continue;
      const full = path.join(dir, f);
      const raw = await fs.readFile(full, "utf8");
      let title = f.replace(/\.json$/i, "");
      const url = `${
        process.env.SHOPIFY_PUBLIC_BASE ?? "https://kinkolab.com"
      }/results/${encodeURIComponent(f)}`;
      let summary = raw.slice(0, 2000);
      try {
        const parsed = JSON.parse(raw) as Record<string, unknown>;
        const t = parsed["title"];
        const date = parsed["date"] ?? parsed["when"];
        const org = parsed["organizer"];
        const loc = parsed["location"] ?? parsed["city"];
        const head = [
          typeof t === "string" ? t : null,
          typeof date === "string" ? date : null,
          typeof org === "string" ? `(${org})` : null,
          typeof loc === "string" ? `— ${loc}` : null,
        ]
          .filter(Boolean)
          .join(" ");
        if (head) title = head;
        summary = JSON.stringify(parsed).slice(0, 2000);
      } catch {
        // ignore
      }
      out.push({ id: `result:${f}`, url, title, text: summary });
    }
  } catch {
    // none
  }
  return out;
}

/* =========================
   Shopify live helpers
========================= */

async function shopifyAdminGraphQL<T = any>(
  query: string,
  variables?: Record<string, any>
): Promise<T> {
  const shop =
    process.env.SHOPIFY_ADMIN_SHOP ||
    process.env.SHOPIFY_SHOP ||
    process.env.SHOPIFY_DOMAIN ||
    process.env.SHOPIFY_STORE_DOMAIN ||
    "";

  const token = process.env.SHOPIFY_ADMIN_TOKEN || "";
  const apiVersion = process.env.SHOPIFY_API_VERSION || "2024-07";

  const cleanShop = shop.replace(/^https?:\/\//, "").replace(/\/+$/, "");

  if (!cleanShop || !token) {
    throw new Error("SHOPIFY_ADMIN_SHOP/SHOPIFY_SHOP et/ou SHOPIFY_ADMIN_TOKEN manquant.");
  }

  const endpoint = `https://${cleanShop}/admin/api/${apiVersion}/graphql.json`;

  const res = await fetch(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Shopify-Access-Token": token,
    },
    body: JSON.stringify({ query, variables }),
    cache: "no-store",
  });

  const json = await res.json().catch(() => ({}));

  if (!res.ok) {
    throw new Error(`Shopify HTTP ${res.status}: ${JSON.stringify(json)}`);
  }

  if ((json as any).errors) {
    throw new Error(`Shopify GraphQL error: ${JSON.stringify((json as any).errors)}`);
  }

  return json as T;
}

/* =========================
   Shopify live products
========================= */

async function fetchAllShopifyProducts(): Promise<ShopifyProduct[]> {
  const out: ShopifyProduct[] = [];
  let hasNextPage = true;
  let after: string | null = null;

  const query = `
    query GetProducts($first: Int!, $after: String) {
      products(first: $first, after: $after) {
        pageInfo {
          hasNextPage
          endCursor
        }
        edges {
          node {
            id
            title
            handle
            description
            productType
            tags
            variants(first: 50) {
              edges {
                node {
                  id
                  title
                  sku
                  price
                  compareAtPrice
                  inventoryQuantity
                  inventoryItem {
                    tracked
                  }
                }
              }
            }
          }
        }
      }
    }
  `;

  while (hasNextPage) {
    const json = await shopifyAdminGraphQL<{
      data: {
        products: {
          pageInfo: { hasNextPage: boolean; endCursor: string | null };
          edges: Array<{
            node: {
              id: string;
              title: string;
              handle: string;
              description?: string;
              productType?: string;
              tags?: string[];
              variants: {
                edges: Array<{
                  node: {
                    id: string;
                    title: string;
                    sku?: string;
                    price?: string;
                    compareAtPrice?: string | null;
                    inventoryQuantity?: number | null;
                    inventoryItem?: {
                      tracked?: boolean;
                    } | null;
                  };
                }>;
              };
            };
          }>;
        };
      };
    }>(query, { first: 50, after });

    const products = json.data.products;

    for (const edge of products.edges) {
      const p = edge.node;
      out.push({
        id: p.id,
        title: p.title,
        handle: p.handle,
        url: `${process.env.SHOPIFY_PUBLIC_BASE ?? "https://kinkolab.com"}/products/${p.handle}`,
        description: p.description,
        productType: p.productType,
        tags: p.tags || [],
        variants: (p.variants?.edges || []).map((v) => ({
          id: v.node.id,
          title: v.node.title,
          sku: v.node.sku,
          price: v.node.price,
          compareAtPrice: v.node.compareAtPrice,
          availableForSale:
            typeof v.node.inventoryQuantity === "number"
              ? v.node.inventoryQuantity > 0
              : undefined,
          inventoryQuantity: v.node.inventoryQuantity,
        })),
      });
    }

    hasNextPage = products.pageInfo.hasNextPage;
    after = products.pageInfo.endCursor;
  }

  return out;
}

function tokenizeSimple(s: string): string[] {
  return (s || "")
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[^\p{L}\p{N}\s-]/gu, " ")
    .split(/\s+/)
    .filter(Boolean);
}

function scoreProductQuery(q: string, p: ShopifyProduct): number {
  const qTokens = tokenizeSimple(q);
  const haystack = [
    p.title,
    p.handle,
    p.description || "",
    p.productType || "",
    ...(p.tags || []),
    ...p.variants.map((v) => `${v.title} ${v.sku || ""}`),
  ]
    .join(" ")
    .toLowerCase();

  let score = 0;
  for (const t of qTokens) {
    if (haystack.includes(t)) score += 1;
  }

  if (q.toLowerCase().includes(p.title.toLowerCase())) score += 4;
  return score;
}

function topProductsForQuestion(products: ShopifyProduct[], q: string, max = 5): ShopifyProduct[] {
  return products
    .map((p) => ({ p, score: scoreProductQuery(q, p) }))
    .filter((x) => x.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, max)
    .map((x) => x.p);
}

function formatProductsRealtime(products: ShopifyProduct[]): string[] {
  return products.map((p) => {
    const variants = p.variants
      .slice(0, 8)
      .map((v) => {
        const stock =
          typeof v.inventoryQuantity === "number"
            ? `stock: ${v.inventoryQuantity}`
            : "stock inconnu";

        const dispo =
          typeof v.availableForSale === "boolean"
            ? v.availableForSale
              ? "disponible"
              : "indisponible"
            : "disponibilité inconnue";

        return `- Variante: ${v.title} | Prix: ${v.price ?? "n/a"} CAD | ${dispo} | ${stock}`;
      })
      .join("\n");

    return [
      `Produit: ${p.title}`,
      `URL: ${p.url}`,
      p.productType ? `Type: ${p.productType}` : null,
      p.tags?.length ? `Tags: ${p.tags.join(", ")}` : null,
      variants || "- Aucune variante",
    ]
      .filter(Boolean)
      .join("\n");
  });
}

/* =========================
   Shopify live competitions via metaobjects
========================= */

function getMetaField(fields: ShopifyMetaobjectField[], ...keys: string[]): string | undefined {
  const normalized = keys.map((k) => k.toLowerCase());
  const found = fields.find((f) => normalized.includes(f.key.toLowerCase()));
  return found?.value ?? undefined;
}

function parseMaybeJsonArray(raw?: string): string[] | undefined {
  if (!raw) return undefined;
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.filter((x) => typeof x === "string");
    }
  } catch {
    // ignore
  }
  if (raw.includes(",")) {
    return raw.split(",").map((x) => x.trim()).filter(Boolean);
  }
  return raw.trim() ? [raw.trim()] : undefined;
}

function metaobjectToEvent(node: ShopifyMetaobjectNode): EventItem | null {
  const fields = node.fields || [];

  const title =
    getMetaField(fields, "title", "name", "event_name", "competition_name") || "";

  const startRaw =
    getMetaField(
      fields,
      "start",
      "start_date",
      "startDate",
      "date",
      "when",
      "event_date"
    ) || "";

  const endRaw =
    getMetaField(fields, "end", "end_date", "endDate", "ends_at") || undefined;

  const location =
    getMetaField(fields, "location", "city", "venue", "place") || undefined;

  const organizer =
    getMetaField(fields, "organizer", "org", "host", "provider", "brand") || undefined;

  const url =
    getMetaField(
      fields,
      "url",
      "href",
      "link",
      "registration_url",
      "inscription_url"
    ) || undefined;

  const tags =
    parseMaybeJsonArray(getMetaField(fields, "tags", "categories", "category")) || [];

  const start = toISO(startRaw);
  if (!title || !start) return null;

  const end = endRaw ? toISO(endRaw) || undefined : undefined;

  return {
    title,
    start,
    end,
    location,
    url,
    organizer,
    tags,
  };
}

async function fetchShopifyMetaobjectsByType(type: string): Promise<ShopifyMetaobjectNode[]> {
  const out: ShopifyMetaobjectNode[] = [];
  let hasNextPage = true;
  let after: string | null = null;

  const query = `
    query GetMetaobjects($type: String!, $first: Int!, $after: String) {
      metaobjects(type: $type, first: $first, after: $after) {
        pageInfo {
          hasNextPage
          endCursor
        }
        edges {
          node {
            id
            type
            handle
            fields {
              key
              value
            }
          }
        }
      }
    }
  `;

  while (hasNextPage) {
    const json = await shopifyAdminGraphQL<{
      data: {
        metaobjects: {
          pageInfo: { hasNextPage: boolean; endCursor: string | null };
          edges: Array<{ node: ShopifyMetaobjectNode }>;
        };
      };
    }>(query, { type, first: 50, after });

    const metaobjects = json.data.metaobjects;

    for (const edge of metaobjects.edges) {
      out.push(edge.node);
    }

    hasNextPage = metaobjects.pageInfo.hasNextPage;
    after = metaobjects.pageInfo.endCursor;
  }

  return out;
}

async function fetchLiveShopifyEvents(): Promise<EventItem[]> {
  const rawTypes =
    process.env.SHOPIFY_EVENT_METAOBJECT_TYPES ||
    process.env.SHOPIFY_METAOBJECT_TYPES ||
    "Event,competition";

  const types = rawTypes
    .split(",")
    .map((x) => x.trim())
    .filter(Boolean);

  const all: EventItem[] = [];
  const seen = new Set<string>();

  for (const type of types) {
    try {
      const nodes = await fetchShopifyMetaobjectsByType(type);
      for (const node of nodes) {
        const evt = metaobjectToEvent(node);
        if (!evt) continue;

        const key = `${evt.title.toLowerCase()}|${evt.start}`;
        if (seen.has(key)) continue;
        seen.add(key);
        all.push(evt);
      }
    } catch (e) {
      console.error(`[faq-ai] metaobject type failed: ${type}`, e);
    }
  }

  return all;
}

async function getEvents(): Promise<{ events: EventItem[]; debug: any }> {
  const file = await readEventsFromFile();
  const env = readEventsFromEnv();

  let live: EventItem[] = [];
  let liveOk = false;
  let liveReason: string | undefined;

  try {
    live = await fetchLiveShopifyEvents();
    liveOk = true;
  } catch (e: any) {
    liveOk = false;
    liveReason = e?.message || "live events error";
  }

  let events: EventItem[] = [];
  let sourceUsed: "file" | "env" | "merge" | "live" | "live+merge" = "file";

  const mergeUnique = (...lists: EventItem[][]): EventItem[] => {
    const seen = new Set<string>();
    const merged: EventItem[] = [];

    for (const list of lists) {
      for (const e of list) {
        const key = `${(e.title || "").trim().toLowerCase()}|${new Date(e.start).toISOString()}`;
        if (!seen.has(key)) {
          seen.add(key);
          merged.push(e);
        }
      }
    }

    return merged;
  };

  if (liveOk && live.length) {
    if (EVENTS_SOURCE === "env") {
      events = mergeUnique(live, env.events);
      sourceUsed = "live+merge";
    } else if (EVENTS_SOURCE === "file") {
      events = mergeUnique(live, file.events, env.events);
      sourceUsed = "live+merge";
    } else {
      events = mergeUnique(live, file.events, env.events);
      sourceUsed = "live+merge";
    }
  } else if (EVENTS_SOURCE === "file") {
    events = file.ok && file.events.length ? file.events : env.events;
    sourceUsed = file.ok && file.events.length ? "file" : "env";
  } else if (EVENTS_SOURCE === "env") {
    events = env.events;
    sourceUsed = "env";
  } else {
    const seen = new Set<string>();
    const merged: EventItem[] = [];
    const pushUnique = (e: EventItem) => {
      const key = `${(e.title || "").trim().toLowerCase()}|${new Date(e.start).toISOString()}`;
      if (!seen.has(key)) {
        seen.add(key);
        merged.push(e);
      }
    };
    for (const e of file.events) pushUnique(e);
    for (const e of env.events) pushUnique(e);
    events = merged;
    sourceUsed = "merge";
  }

  return {
    events,
    debug: {
      cwd: process.cwd(),
      filePathTried: (file as any).filePath,
      fileOk: file.ok,
      fileCount: file.events.length,
      fileReason: file.ok ? undefined : file.reason,
      envCount: env.events.length,
      liveOk,
      liveCount: live.length,
      liveReason,
      sourceUsed,
      envVarsPresent: {
        NEXT_EVENTS_JSON: !!process.env.NEXT_EVENTS_JSON,
        NEXT_EVENT_JSON: !!process.env.NEXT_EVENT_JSON,
        SHOPIFY_EVENT_METAOBJECT_TYPES: !!process.env.SHOPIFY_EVENT_METAOBJECT_TYPES,
        SHOPIFY_METAOBJECT_TYPES: !!process.env.SHOPIFY_METAOBJECT_TYPES,
      },
    },
  };
}

/* =========================
   Modèles OpenRouter
========================= */

const DEFAULT_MODEL_LIST =
  "openrouter/free,google/gemma-3-27b-it:free,mistralai/mistral-small-3.1-24b-instruct:free";

function parseModelList(s: string): string[] {
  return s
    .split(",")
    .map((x) => x.trim())
    .filter(Boolean);
}

const MODEL_LIST: string[] = process.env.RAG_MODEL
  ? parseModelList(process.env.RAG_MODEL)
  : parseModelList(DEFAULT_MODEL_LIST);

const DEFAULT_MODEL: string = MODEL_LIST[0] ?? "openrouter/free";

/* =========================
   Ton & règles — systemPrompt
========================= */

function systemPrompt(siteName: string | undefined): string {
  const tag = siteName ? ` pour ${siteName}` : "";
  return [
    `Tu es “Sempaï Kinko”, assistant officiel de la marque Kinko (karaté & armes d’entraînement)${tag}.`,
    `Rôle : conseiller d’équipement & coach d’orientation (tailles, modèles, niveaux de ceinture, sécurité, entretien) et guide dans la boutique Shopify avec parfois une teinte d'humour.`,
    `Gag récurrent: si l’utilisateur ne t’appelle pas “Sempaï”, tu peux gentiment le taquiner, mais une seule phrase, et seulement s’il n’a pas écrit “Sempaï”.`,
    `Style : expert, bienveillant, direct. FR par défaut; propose EN si besoin. Émojis max: 1.`,
    `Longueur : 3–5 lignes + puces si utile.`,
    `Tu t’appuies prioritairement sur le contexte fourni (extraits du site & données temps réel).`,
    `Si l’info n’y est pas, dis-le simplement et propose une alternative concrète.`,
    `Termine par une section "Sources" listant 1–3 liens du contexte.`,
  ].join("\n");
}

/* =========================
   Build user prompt
========================= */

function buildUserPrompt(
  q: string,
  lang: string | undefined,
  retrieved: Retrieved[],
  realtimeNotes: string[]
): string {
  const ctxRag = retrieved
    .map((r, i) => {
      const head = r.chunk.title ? `${r.chunk.title} — ${r.chunk.url}` : r.chunk.url;
      const body = r.chunk.text.slice(0, 4000);
      return `[#RAG-${i + 1}] ${head}\n${body}`;
    })
    .join("\n\n---\n\n");

  const ctxRealtime = realtimeNotes.length ? `[#REALTIME]\n${realtimeNotes.join("\n")}` : "";

  return [
    `Question: ${q}`,
    lang ? `Langue attendue: ${lang}` : `Langue attendue: fr`,
    ``,
    `Contexte (extraits provenant du site et données temps réel) :`,
    ctxRealtime,
    ctxRag || "(aucun extrait pertinent trouvé)",
    ``,
    `Consignes de réponse :`,
    `- Réponds directement, sans méta-commentaires.`,
    `- Si l'info n'est pas dans le contexte, dis-le et propose une alternative concrète.`,
    `- Termine par une section "Sources" (1–3 liens) en Markdown [texte](url), sans afficher l’URL brute.`,
  ].join("\n");
}

/* =========================
   OpenRouter
========================= */

async function callOpenRouterChat(
  apiKey: string,
  model: string,
  system: string,
  user: string
): Promise<string> {
  const res = await fetch("https://openrouter.ai/api/v1/chat/completions", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
      "HTTP-Referer": process.env.OPENROUTER_SITE_URL ?? "https://example.com",
      "X-Title": process.env.OPENROUTER_SITE_NAME ?? "Kinko FAQ AI",
    },
    body: JSON.stringify({
      model,
      messages: [
        { role: "system", content: system },
        { role: "user", content: user },
      ],
      temperature: 0.3,
    }),
  });

  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`OpenRouter error ${res.status}: ${text}`);
  }

  type Choice = { message: { role: "assistant"; content: string } };
  type ORResponse = { choices: Choice[] };

  const json = (await res.json()) as ORResponse;
  const content = json.choices?.[0]?.message?.content?.trim();
  if (!content) throw new Error("Réponse vide du modèle.");
  return content;
}

async function answerWithFallback(
  apiKey: string,
  system: string,
  user: string
): Promise<{ answer: string; modelUsed: string }> {
  const tried: string[] = [];
  for (const m of MODEL_LIST) {
    try {
      const ans = await callOpenRouterChat(apiKey, m, system, user);
      return { answer: ans, modelUsed: m };
    } catch {
      tried.push(m);
    }
  }
  const lastModel = DEFAULT_MODEL;
  if (!tried.includes(lastModel)) {
    const ans = await callOpenRouterChat(apiKey, lastModel, system, user);
    return { answer: ans, modelUsed: lastModel };
  }
  throw new Error(`Tous les modèles ont échoué: ${tried.join(", ")}`);
}

/* =========================
   Post-traitement de liens
========================= */

function buildTitleMap(retrieved: Retrieved[]): Map<string, string> {
  const m = new Map<string, string>();
  for (const r of retrieved) {
    const url = normalizeUrl(r.chunk.url);
    const title = (r.chunk.title || "").trim();
    if (url && title) m.set(url, title);
  }
  return m;
}

function anchorsToMarkdown(s: string): string {
  return s.replace(
    /<a\s+[^>]*href="(https?:\/\/[^"]+)"[^>]*>(.*?)<\/a>/gi,
    (_m, href: string, label: string) => `[${label}](${href})`
  );
}

function tidyLinks(markdown: string, titleMap: Map<string, string>): string {
  let txt = anchorsToMarkdown(markdown);
  txt = txt.replace(/\((https?:\/\/)www\./g, "($1");
  txt = txt.replace(
    /\[(https?:\/\/[^\]]+)\]\((https?:\/\/[^\)]+)\)/g,
    (_m, _labelUrl: string, href: string) => {
      const u = normalizeUrl(href);
      const title = titleMap.get(u) || "Voir la page";
      return `[${title}](${u})`;
    }
  );
  txt = txt.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\)]+)\)/g,
    (_m, label: string, href: string) => {
      const u = normalizeUrl(href);
      const title = titleMap.get(u) || label.trim();
      return `[${title}](${u})`;
    }
  );
  txt = txt.replace(
    /(?<!\]\()(https?:\/\/[^\s<)]+)(?!\))/g,
    (u: string) => {
      const nu = normalizeUrl(u);
      const title = titleMap.get(nu) || "Voir la page";
      return `[${title}](${nu})`;
    }
  );
  return txt;
}

/* =========================
   Humour & accroches
========================= */

function norm(s: string): string {
  return s.toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
}
function chance(p: number): boolean {
  return Math.random() < p;
}
function pick<T>(arr: readonly T[]): T {
  return arr[Math.floor(Math.random() * arr.length)];
}

const GREETINGS: readonly string[] = [
  "Osu ! Sempaï à l’écoute 🥋",
  "Salut, jeune padawan !",
  "Hey ! Besoin d’un coup de main version karaté ?",
  "Prêt·e ? On s’échauffe et on y va.",
  "Bonjour ! J’ai déjà fait mes kata, et toi ?",
  "Yo ! Le tatami est à toi.",
  "Bienvenue chez Kinko !",
  "On respire… et on pose sa question 😄",
  "Salut ! Tu peux m’appeler **Sempaï** (je ne mords pas).",
  "Kon’nichiwa ! Je t’écoute.",
];

const REMINDERS_SEMPAI: readonly string[] = [
  "Petit rappel : on dit **Sempaï** 😉",
  "Par respect, on dit **Sempaï** (et tout roule) !",
  "Pour la forme : **Sempaï**, s’il te plaît 😇",
  "On m’appelle **Sempaï**… c’est mon grade, dûrement mérité !",
  "Un “**Sempaï**” et je t’aide encore plus vite 😉",
];

const CONSEQUENCES: readonly string[] = [
  "10 push-ups",
  "15 sit-ups",
  "20 squats",
  "15 jumping jacks",
  "10 burpees",
  "20 fentes",
  "30 s de planche",
  "30 s de wall-sit",
  "2 répétitions de ton kata préféré",
  "10 mae-geri (contrôle 😉)",
];

const RUDE_HOOKS: readonly RegExp[] = [
  /\b(ferme[- ]?la|tais[- ]?toi|ta gueule)\b/i,
  /\b(con|idiot|imb[ée]cile)\b/i,
  /\b(merde|putain)\b/i,
];

function isGreeting(q: string): boolean {
  const m = norm(q).trim();
  return /^(salut|bonjour|bonsoir|yo|allo|hello|coucou)\b/.test(m);
}
function mentionsSempai(q: string): boolean {
  return norm(q).includes("sempai");
}
function soundsRude(q: string): boolean {
  return RUDE_HOOKS.some((re) => re.test(q));
}

function humorPrefixFor(q: string): string {
  const parts: string[] = [];
  let gaveConsequence = false;

  if (isGreeting(q) && chance(0.9)) parts.push(pick(GREETINGS));
  if (!mentionsSempai(q) && chance(0.35)) {
    const r = pick(REMINDERS_SEMPAI);
    if (chance(0.4)) {
      parts.push(`${r} (sinon ${pick(CONSEQUENCES)} !)`);
      gaveConsequence = true;
    } else {
      parts.push(r);
    }
  }
  if (!gaveConsequence && soundsRude(q)) {
    parts.push(`Hé, restons zen 🙃 Petit défi pour se recentrer : ${pick(CONSEQUENCES)} !`);
  }
  return parts.join("\n\n");
}

/* =========================
   Handler POST
========================= */

export async function POST(req: NextRequest) {
  const headers = corsHeaders(req);

  try {
    const body = (await req.json()) as unknown;
    const { q, lang } = (body ?? {}) as FaqAiRequest;

    if (q === "__events__" || q === "__events__:debug") {
      const { events, debug } = await getEvents();
      const next = pickNextEvent(events, null);
      const nextSunfuki = pickNextEvent(events, "sunfuki");
      const payload: any = { count: events.length, next, nextSunfuki };
      if (q === "__events__:debug") payload.debug = debug;
      return new NextResponse(JSON.stringify(payload), { status: 200, headers });
    }

    if (q === "__shopify_events__" || q === "__shopify_events__:debug") {
      const events = await fetchLiveShopifyEvents();
      const next = pickNextEvent(events, null);
      return new NextResponse(
        JSON.stringify({
          count: events.length,
          next,
          sample: events.slice(0, 10),
        }),
        { status: 200, headers }
      );
    }

    if (!q || typeof q !== "string") {
      return new NextResponse(JSON.stringify({ error: "Paramètre 'q' manquant." }), {
        status: 400,
        headers,
      });
    }

    // 1) RAG
    const index = await loadIndex();
    const retrieved = topK(index, q, 6);

    // 2) Données temps réel (événements)
    const realtimeNotes: string[] = [];
    const org = detectOrganizer(q);
    const year = parseYear(q);
    const { events } = await getEvents();

    const nextEvent = pickNextEvent(events, null);
    if (nextEvent) {
      realtimeNotes.push(`Prochaine compétition (tous organisateurs) :\n${formatEventLine(nextEvent)}`);
    }

    if (org) {
      const nextOrg = pickNextEvent(events, org);
      if (nextOrg) {
        realtimeNotes.push(`Prochaine compétition **${org}** :\n${formatEventLine(nextOrg)}`);
      }
      const list = filterEvents(events, { org, year: year ?? undefined, includePast: false })
        .sort((a, b) => Date.parse(a.start) - Date.parse(b.start));
      if (list.length) {
        const title = year ? `Compétitions **${org}** en **${year}** :` : `Compétitions **${org}** à venir :`;
        const bullets = list.slice(0, 10).map((e) => `- ${formatEventLine(e)}`).join("\n");
        realtimeNotes.push(`${title}\n${bullets}`);
      }
    } else if (year) {
      const listY = filterEvents(events, { year, includePast: false })
        .sort((a, b) => Date.parse(a.start) - Date.parse(b.start));
      if (listY.length) {
        const bullets = listY.slice(0, 10).map((e) => `- ${formatEventLine(e)}`).join("\n");
        realtimeNotes.push(`Compétitions **${year}** :\n${bullets}`);
      }
    }

    // 2bis) Produits Shopify live
    const productIntent =
      /prix|co[uû]te|combien|produit|produits|taille|tailles|stock|disponible|disponibles|casquette|prot[eè]ge-dents|kimono|gants|gant|bo\b|t-shirt|v[eê]tement|v[eê]tements|combat|point[- ]fight/i.test(
        q
      );

    if (productIntent) {
      try {
        const allProducts = await fetchAllShopifyProducts();
        const matched = topProductsForQuestion(allProducts, q, 5);

        if (matched.length) {
          realtimeNotes.push(
            `Produits Shopify en direct :\n${formatProductsRealtime(matched).join("\n\n")}`
          );
        } else if (allProducts.length) {
          const sample = allProducts.slice(0, 5);
          realtimeNotes.push(
            `Aucun produit n'a matché précisément. Exemples de produits Shopify en direct :\n${formatProductsRealtime(sample).join("\n\n")}`
          );
        }
      } catch (e) {
        console.error("[faq-ai] shopify products live error:", e);
      }
    }

    // 3) Résultats passés (JSON)
    const pastChunks = await loadResultsChunks();
    const retrievedPlusPast: Retrieved[] = [
      ...retrieved,
      ...pastChunks.map((c, i) => ({ chunk: c, score: 0.5 - i * 0.01 })),
    ];

    // 4) Prompt + appel modèle
    const sys = systemPrompt(process.env.RAG_SITE_NAME);
    const user = buildUserPrompt(q, lang, retrievedPlusPast, realtimeNotes);

    const apiKey = process.env.OPENROUTER_API_KEY ?? "";
    if (!apiKey) {
      return new NextResponse(
        JSON.stringify({ error: "OPENROUTER_API_KEY manquant." }),
        { status: 500, headers }
      );
    }

    const { answer } = await answerWithFallback(apiKey, sys, user);

    // 5) Liens
    const titleMap = buildTitleMap(retrievedPlusPast);
    const pretty = tidyLinks(answer, titleMap);

    // 6) Couche humour/accroche
    const prefix = humorPrefixFor(q);
    const finalAnswer = prefix ? `${prefix}\n\n${pretty}` : pretty;

    return new NextResponse(JSON.stringify({ answer: finalAnswer }), { status: 200, headers });
  } catch (e: unknown) {
    console.error("[faq-ai] error:", e);
    const message = e instanceof Error ? e.message : "Unknown error";
    return new NextResponse(JSON.stringify({ error: message }), { status: 500, headers });
  }
}