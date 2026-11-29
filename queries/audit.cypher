// Two hops: card -> source turn. `access` only moves when the card is pulled.
MATCH (c:Card {id: $id})-[:FROM]->(t:Turn)
RETURN c.text AS card, t.text AS turn, t.ts AS ts, c.access AS access
