import { BadRequestException, Body, Controller, Delete, Get, HttpCode, Param, Post, Put, Query } from '@nestjs/common';
import { Deal, STAGES, Stage } from '../common/models';
import { ParseIdPipe, matches } from '../common/parse-id.pipe';
import { StoreService } from '../common/store.service';
import { CreateDealDto, UpdateDealDto } from './deal.dto';

@Controller('deals')
export class DealsController {
  constructor(private readonly store: StoreService) {}

  @Get()
  list(@Query('q') q?: string, @Query('stage') stage?: string): Deal[] {
    if (stage !== undefined && stage !== '' && !STAGES.includes(stage as Stage)) {
      throw new BadRequestException(`stage must be one of ${STAGES.join(', ')}`);
    }
    return [...this.store.deals.values()].filter((d) => matches(d.title, q) && (!stage || d.stage === stage));
  }

  @Post()
  create(@Body() dto: CreateDealDto): Deal {
    this.store.checkCompanyRef(dto.companyId);
    this.store.checkContactRef(dto.contactId);
    const deal: Deal = {
      id: this.store.nextId('deals'),
      title: dto.title,
      amount: dto.amount ?? 0,
      stage: dto.stage ?? 'lead',
      companyId: dto.companyId ?? null,
      contactId: dto.contactId ?? null,
    };
    this.store.deals.set(deal.id, deal);
    return deal;
  }

  @Get(':id')
  get(@Param('id', ParseIdPipe) id: number): Deal {
    return this.store.requireDeal(id);
  }

  @Put(':id')
  update(@Param('id', ParseIdPipe) id: number, @Body() dto: UpdateDealDto): Deal {
    const deal = this.store.requireDeal(id);
    this.store.checkCompanyRef(dto.companyId);
    this.store.checkContactRef(dto.contactId);
    if (dto.title !== undefined) deal.title = dto.title;
    if (dto.amount !== undefined) deal.amount = dto.amount;
    if (dto.stage !== undefined) deal.stage = dto.stage;
    if (dto.companyId !== undefined) deal.companyId = dto.companyId;
    if (dto.contactId !== undefined) deal.contactId = dto.contactId;
    return deal;
  }

  @Delete(':id')
  @HttpCode(204)
  remove(@Param('id', ParseIdPipe) id: number): void {
    this.store.requireDeal(id);
    this.store.deals.delete(id);
  }
}
