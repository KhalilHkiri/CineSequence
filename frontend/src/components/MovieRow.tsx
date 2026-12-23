import { useId, useRef } from "react";
import type { Movie } from "../api";
import { MovieCard } from "./MovieCard";

interface Props {
  title: string;
  movies: Movie[];
  reasonFor?: (movie: Movie) => string | undefined;
}

export function MovieRow({ title, movies, reasonFor }: Props) {
  const headingId = useId();
  const list = useRef<HTMLUListElement>(null);

  const scroll = (direction: 1 | -1) =>
    list.current?.scrollBy({ left: direction * list.current.clientWidth * 0.85 });

  return (
    <section className="row" aria-labelledby={headingId}>
      <div className="row-head">
        <h2 id={headingId}>{title}</h2>
        <div className="row-arrows">
          <button onClick={() => scroll(-1)} aria-label={`Scroll ${title} back`}>
            <Arrow path="M15 5l-7 7 7 7" />
          </button>
          <button onClick={() => scroll(1)} aria-label={`Scroll ${title} forward`}>
            <Arrow path="M9 5l7 7-7 7" />
          </button>
        </div>
      </div>
      <ul className="row-list" ref={list}>
        {movies.map((movie) => (
          <li key={movie.id}>
            <MovieCard movie={movie} reason={reasonFor?.(movie)} />
          </li>
        ))}
      </ul>
    </section>
  );
}

function Arrow({ path }: { path: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
      <path d={path} />
    </svg>
  );
}
