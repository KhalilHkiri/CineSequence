export interface Movie {
  id: number;
  title: string;
  year: number | null;
  genres: string[];
  rating_average: number | null;
  rating_count: number;
}

export interface Home {
  rows: { title: string; movies: Movie[] }[];
  has_posters: boolean;
  can_share: boolean;
}

export interface MovieDetails {
  movie: Movie;
  overview: string | null;
  similar: Movie[];
}

export interface Pick {
  movie: Movie;
  because: Movie[];
}

export interface Recommendations {
  picks: Pick[];
  because_rows: { liked: Movie; movies: Movie[] }[];
}

export interface MovieRating {
  movie_id: number;
  rating: number;
}

async function send(path: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(`/api${path}`, init);
  if (!response.ok) throw new Error(`Request to ${path} failed with status ${response.status}`);
  return response;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  return (await send(path, init)).json() as Promise<T>;
}

function json(method: string, body: unknown): RequestInit {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export const api = {
  home: (signal: AbortSignal) => request<Home>("/home", { signal }),
  details: (id: number, signal: AbortSignal) => request<MovieDetails>(`/movies/${id}`, { signal }),
  search: (query: string, signal: AbortSignal) =>
    request<Movie[]>(`/movies?q=${encodeURIComponent(query)}`, { signal }),
  recommend: (ratings: MovieRating[], signal: AbortSignal) =>
    request<Recommendations>("/recommendations", { ...json("POST", { ratings }), signal }),
  /** Replaces what this visitor shares for training. An empty list deletes it. */
  share: (visitorId: string, ratings: MovieRating[]) =>
    send("/shared-ratings", json("PUT", { visitor_id: visitorId, ratings })),
};
