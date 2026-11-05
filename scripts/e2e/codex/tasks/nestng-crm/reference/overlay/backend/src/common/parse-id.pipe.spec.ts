import { BadRequestException } from '@nestjs/common';
import { ParseIdPipe, matches } from './parse-id.pipe';

describe('ParseIdPipe', () => {
  const pipe = new ParseIdPipe();

  it('parses a positive integer', () => {
    expect(pipe.transform('42')).toBe(42);
  });

  it.each(['abc', '-1', '1.5', ''])('rejects %p', (value) => {
    expect(() => pipe.transform(value)).toThrow(BadRequestException);
  });
});

describe('matches', () => {
  it('is case-insensitive', () => {
    expect(matches('Acme Corp', 'acme')).toBe(true);
    expect(matches('Acme Corp', 'CORP')).toBe(true);
  });

  it('matches everything for an empty query', () => {
    expect(matches('anything', '')).toBe(true);
    expect(matches(null, undefined)).toBe(true);
  });

  it('does not match a missing text', () => {
    expect(matches(null, 'x')).toBe(false);
  });
});
