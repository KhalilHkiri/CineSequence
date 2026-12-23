import { useState, type ReactNode } from "react";
import type { Movie } from "../api";
import { useApp } from "../context";

interface Look {
  background: string;
  shape: string;
  text: string;
  art: ReactNode;
}

// Designed covers for movies without a poster: one colour pair and one motif per genre.
const LOOKS: Record<string, Look> = {
  Horror: look("#2b1118", "#d8304a", "#ffe9e4", <path d="M0 0h200L100 190z" />),
  Animation: look(
    "#ffd35c",
    "#f0603a",
    "#2a1a10",
    <>
      <circle cx="58" cy="62" r="42" />
      <circle cx="138" cy="48" r="26" />
      <circle cx="130" cy="124" r="36" />
    </>,
  ),
  "Sci-Fi": look(
    "#10264a",
    "#59c3e8",
    "#eaf6ff",
    <g fill="none" stroke="currentColor" strokeWidth="9">
      <circle cx="100" cy="88" r="70" />
      <circle cx="100" cy="88" r="46" />
      <circle cx="100" cy="88" r="21" fill="currentColor" />
    </g>,
  ),
  Crime: look(
    "#1f2a2c",
    "#d9c48a",
    "#f7f1de",
    <>
      {[0, 1, 2, 3, 4, 5].map((bar) => (
        <path key={bar} d={`M0 ${14 + bar * 28}h200v13H0z`} />
      ))}
    </>,
  ),
  Romance: look(
    "#f3c6c4",
    "#c2354f",
    "#3c0f1c",
    <>
      <circle cx="76" cy="88" r="54" opacity="0.85" />
      <circle cx="126" cy="88" r="54" opacity="0.6" />
    </>,
  ),
  Action: look(
    "#e4572e",
    "#2a1410",
    "#fff1e4",
    <>
      <path d="M-20 180 120 0h40L20 180z" />
      <path d="M70 180 210 0h40L110 180z" />
    </>,
  ),
  Comedy: look("#1f7a6d", "#ffd98a", "#f4fff4", <path d="M22 70h156a78 78 0 0 1-156 0z" />),
  Thriller: look("#3a3358", "#b9a6f2", "#f4f0ff", <path d="M200 0v180L0 90z" />),
  Adventure: look(
    "#e9b872",
    "#7a3e1d",
    "#2c1509",
    <path d="M0 180 70 52l42 70 28-42 60 100z" />,
  ),
  Drama: look(
    "#c8d3d0",
    "#34545c",
    "#12262b",
    <>
      <path d="M0 110h200v70H0z" />
      <circle cx="136" cy="70" r="28" />
    </>,
  ),
};
const GENRE_PRIORITY = Object.keys(LOOKS);

function look(background: string, shape: string, text: string, art: ReactNode): Look {
  return { background, shape, text, art };
}

function Cover({ movie }: { movie: Movie }) {
  // The id picks one of the movie's genres and a variation, so neighbours look different.
  const genres = GENRE_PRIORITY.filter((name) => movie.genres.includes(name));
  const { background, shape, text, art } = LOOKS[genres[movie.id % genres.length] ?? "Drama"]!;
  const flip = movie.id % 2 === 0 ? 1 : -1;
  const zoom = 1 + (movie.id % 3) * 0.3;

  const longestWord = Math.max(...movie.title.split(/[\s-]/).map((word) => word.length));
  let size = "large";
  if (movie.title.length > 34 || longestWord > 13) size = "small";
  else if (movie.title.length > 16 || longestWord > 9) size = "medium";
  return (
    <span className="cover" style={{ background, color: text }}>
      <svg viewBox="0 0 200 180" fill="currentColor" style={{ color: shape }}>
        <g transform={`translate(100 88) scale(${flip * zoom} ${zoom}) translate(-100 -88)`}>
          {art}
        </g>
      </svg>
      <span className={`cover-title ${size}`}>{movie.title}</span>
    </span>
  );
}

/** Decorative: the title is always shown as text next to it. */
export function Poster({ movie }: { movie: Movie }) {
  const { hasPosters } = useApp();
  const [failedId, setFailedId] = useState<number | null>(null);
  return (
    <span className="poster" aria-hidden="true">
      {hasPosters && failedId !== movie.id ? (
        <img
          src={`/api/movies/${movie.id}/poster`}
          alt=""
          loading="lazy"
          onError={() => setFailedId(movie.id)}
        />
      ) : (
        <Cover movie={movie} />
      )}
    </span>
  );
}
