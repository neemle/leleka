import { Body, Controller, Delete, Get, HttpCode, Param, Post, Put, Query } from '@nestjs/common';
import { Company } from '../common/models';
import { ParseIdPipe, matches } from '../common/parse-id.pipe';
import { StoreService } from '../common/store.service';
import { CreateCompanyDto, UpdateCompanyDto } from './company.dto';

@Controller('companies')
export class CompaniesController {
  constructor(private readonly store: StoreService) {}

  @Get()
  list(@Query('q') q?: string): Company[] {
    return [...this.store.companies.values()].filter((c) => matches(c.name, q));
  }

  @Post()
  create(@Body() dto: CreateCompanyDto): Company {
    const company: Company = {
      id: this.store.nextId('companies'),
      name: dto.name,
      website: dto.website ?? null,
      industry: dto.industry ?? null,
    };
    this.store.companies.set(company.id, company);
    return company;
  }

  @Get(':id')
  get(@Param('id', ParseIdPipe) id: number): Company {
    return this.store.requireCompany(id);
  }

  @Put(':id')
  update(@Param('id', ParseIdPipe) id: number, @Body() dto: UpdateCompanyDto): Company {
    const company = this.store.requireCompany(id);
    if (dto.name !== undefined) company.name = dto.name;
    if (dto.website !== undefined) company.website = dto.website;
    if (dto.industry !== undefined) company.industry = dto.industry;
    return company;
  }

  @Delete(':id')
  @HttpCode(204)
  remove(@Param('id', ParseIdPipe) id: number): void {
    this.store.requireCompany(id);
    this.store.companies.delete(id);
    for (const contact of this.store.contacts.values()) if (contact.companyId === id) contact.companyId = null;
    for (const deal of this.store.deals.values()) if (deal.companyId === id) deal.companyId = null;
  }
}
